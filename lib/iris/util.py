# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Miscellaneous utility functions.

.. z_reference:: iris.util
   :tags: topic_data_model;topic_slice_combine

   API reference
"""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from collections.abc import Hashable, Iterable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import functools
import inspect
import os
import os.path
import sys
import tempfile
import threading
from typing import TYPE_CHECKING, Any, List, Literal
from warnings import warn
import zlib

import cf_units
from dask import array as da
import numpy as np
import numpy.ma as ma

from iris._data_manager import DataManager
from iris._deprecation import warn_deprecated
from iris._lazy_data import is_lazy_data, is_lazy_masked_data, is_masked_data
from iris.common import SERVICES
from iris.common.lenient import _lenient_client
from iris.coord_systems import GeogCS
import iris.exceptions
import iris.warnings

if TYPE_CHECKING:
    import cartopy
    from numpy.typing import ArrayLike, DTypeLike
    import pyproj
    import shapely

    from iris.coords import AncillaryVariable, CellMeasure, Coord
    from iris.cube import Cube, CubeList


def broadcast_to_shape(array, shape, dim_map, chunks=None):
    """Broadcast an array to a given shape.

    Each dimension of the array must correspond to a dimension in the
    given shape. The result is a read-only view (see :func:`numpy.broadcast_to`).
    If you need to write to the resulting array, make a copy first.

    Parameters
    ----------
    array : :class:`numpy.ndarray`-like
        An array to broadcast.
    shape : :class:`list`, :class:`tuple` etc
        The shape the array should be broadcast to.
    dim_map : :class:`list`, :class:`tuple` etc
        A mapping of the dimensions of *array* to their corresponding
        element in *shape*. *dim_map* must be the same length as the
        number of dimensions in *array*. Each element of *dim_map*
        corresponds to a dimension of *array* and its value provides
        the index in *shape* which the dimension of *array* corresponds
        to, so the first element of *dim_map* gives the index of *shape*
        that corresponds to the first dimension of *array* etc.
    chunks : :class:`tuple`, optional
        If the source array is a :class:`dask.array.Array` and a value is
        provided, then the result will use these chunks instead of the same
        chunks as the source array. Setting chunks explicitly as part of
        broadcast_to_shape is more efficient than rechunking afterwards. See
        also :func:`dask.array.broadcast_to`. Note that the values provided
        here will only be used along dimensions that are new on the result or
        have size 1 on the source array.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    Broadcasting an array of shape (2, 3) to the shape (5, 2, 6, 3)
    where the first dimension of the array corresponds to the second
    element of the desired shape and the second dimension of the array
    corresponds to the fourth element of the desired shape::

        a = np.array([[1, 2, 3], [4, 5, 6]])
        b = broadcast_to_shape(a, (5, 2, 6, 3), (1, 3))

    Broadcasting an array of shape (48, 96) to the shape (96, 48, 12)::

        # a is an array of shape (48, 96)
        result = broadcast_to_shape(a, (96, 48, 12), (1, 0))

    """
    if isinstance(array, da.Array):
        if chunks is not None:
            chunks = list(chunks)
            for src_idx, tgt_idx in enumerate(dim_map):
                # Only use the specified chunks along new dimensions or on
                # dimensions that have size 1 in the source array.
                if array.shape[src_idx] != 1:
                    chunks[tgt_idx] = array.chunks[src_idx]
        broadcast = functools.partial(da.broadcast_to, shape=shape, chunks=chunks)
    else:
        broadcast = functools.partial(np.broadcast_to, shape=shape)

    n_orig_dims = len(array.shape)
    n_new_dims = len(shape) - n_orig_dims
    array = array.reshape(array.shape + (1,) * n_new_dims)

    # Get dims in required order.
    array = np.moveaxis(array, range(n_orig_dims), dim_map)
    new_array = broadcast(array)

    if ma.isMA(array):
        # broadcast_to strips masks so we need to handle them explicitly.
        mask = ma.getmask(array)
        if mask is ma.nomask:
            new_mask = ma.nomask
        else:
            new_mask = broadcast(mask)
        new_array = ma.array(new_array, mask=new_mask)

    elif is_lazy_masked_data(array):
        # broadcast_to strips masks so we need to handle them explicitly.
        mask = da.ma.getmaskarray(array)
        new_mask = broadcast(mask)
        new_array = da.ma.masked_array(new_array, new_mask)

    return new_array


def delta(ndarray, dimension, circular=False):
    """Calculate the difference between values along a given dimension.

    Parameters
    ----------
    ndarray :
        The array over which to do the difference.
    dimension :
        The dimension over which to do the difference on ndarray.
    circular : bool, default=False
        If not False then return n results in the requested dimension
        with the delta between the last and first element included in
        the result otherwise the result will be of length n-1 (where n
        is the length of ndarray in the given dimension's direction)

        If circular is numeric then the value of circular will be added
        to the last element of the given dimension if the last element
        is negative, otherwise the value of circular will be subtracted
        from the last element.

        The example below illustrates the process::

            original array              -180, -90,  0,    90
            delta (with circular=360):    90,  90, 90, -270+360

    Notes
    -----
    .. note::

        The difference algorithm implemented is forward difference:

            >>> import numpy as np
            >>> import iris.util
            >>> original = np.array([-180, -90, 0, 90])
            >>> iris.util.delta(original, 0)
            array([90, 90, 90])
            >>> iris.util.delta(original, 0, circular=360)
            array([90, 90, 90, 90])

    .. note::

        This function maintains laziness when called; it does not realise data.
        See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    if circular is not False:
        _delta = np.roll(ndarray, -1, axis=dimension)
        last_element = [slice(None, None)] * ndarray.ndim
        last_element[dimension] = slice(-1, None)
        last_element = tuple(last_element)

        if not isinstance(circular, bool):
            result = np.where(ndarray[last_element] >= _delta[last_element])[0]
            _delta[last_element] -= circular
            _delta[last_element][result] += 2 * circular

        np.subtract(_delta, ndarray, _delta)
    else:
        _delta = np.diff(ndarray, axis=dimension)

    return _delta


def describe_diff(cube_a, cube_b, output_file=None):
    """Print the differences that prevent compatibility between two cubes.

    Print the differences that prevent compatibility between two cubes, as
    defined by :meth:`iris.cube.Cube.is_compatible()`.

    Parameters
    ----------
    cube_a :
        An instance of :class:`iris.cube.Cube` or
        :class:`iris.cube.CubeMetadata`.
    cube_b :
        An instance of :class:`iris.cube.Cube` or
        :class:`iris.cube.CubeMetadata`.
    output_file : optional
        A :class:`file` or file-like object to receive output. Defaults to
        sys.stdout.

    See Also
    --------
    iris.cube.Cube.is_compatible :
        Check if a Cube is compatible with another.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    .. note::

        Compatibility does not guarantee that two cubes can be merged.
        Instead, this function is designed to provide a verbose description
        of the differences in metadata between two cubes. Determining whether
        two cubes will merge requires additional logic that is beyond the
        scope of this function.

    """
    if output_file is None:
        output_file = sys.stdout

    if cube_a.is_compatible(cube_b):
        output_file.write("Cubes are compatible\n")
    else:
        common_keys = set(cube_a.attributes).intersection(cube_b.attributes)
        for key in common_keys:
            try:
                eq = np.all(cube_a.attributes[key] == cube_b.attributes[key])
            except ValueError as err:
                message = f"Error comparing {key} attributes: {err}"
                raise ValueError(message)
            if not eq:
                output_file.write(
                    '"%s" cube_a attribute value "%s" is not '
                    "compatible with cube_b "
                    'attribute value "%s"\n'
                    % (key, cube_a.attributes[key], cube_b.attributes[key])
                )

        if cube_a.name() != cube_b.name():
            output_file.write(
                'cube_a name "%s" is not compatible '
                'with cube_b name "%s"\n' % (cube_a.name(), cube_b.name())
            )

        if cube_a.units != cube_b.units:
            output_file.write(
                'cube_a units "%s" are not compatible with cube_b units "%s"\n'
                % (cube_a.units, cube_b.units)
            )

        if cube_a.cell_methods != cube_b.cell_methods:
            output_file.write(
                "Cell methods\n%s\nand\n%s\nare not compatible\n"
                % (cube_a.cell_methods, cube_b.cell_methods)
            )


Axis = Literal["X", "Y", "Z", "T"]


def guess_coord_axis(coord) -> Axis | None:
    """Return a "best guess" axis name of the coordinate.

    Heuristic categorisation of the coordinate into either label
    'T', 'Z', 'Y', 'X' or None.

    Parameters
    ----------
    coord :
        The :class:`iris.coords.Coord`.

    Returns
    -------
    {'T', 'Z', 'Y', 'X'} or None.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    The ``guess_coord_axis`` behaviour can be skipped by setting the
    :attr:`~iris.coords.Coord.ignore_axis` property on `coord` to ``False``.

    """
    axis: Axis | None = None

    if hasattr(coord, "ignore_axis") and coord.ignore_axis is True:
        return axis

    elif coord.standard_name in (
        "longitude",
        "grid_longitude",
        "projection_x_coordinate",
    ):
        axis = "X"
    elif coord.standard_name in (
        "latitude",
        "grid_latitude",
        "projection_y_coordinate",
    ):
        axis = "Y"
    elif coord.units.is_convertible("hPa") or coord.attributes.get("positive") in (
        "up",
        "down",
    ):
        axis = "Z"
    elif coord.units.is_time_reference():
        axis = "T"

    return axis


def rolling_window(
    a: np.ndarray | da.Array,
    window: int = 1,
    step: int = 1,
    axis: int = -1,
) -> np.ndarray | da.Array:
    """Make an ndarray with a rolling window of the last dimension.

    Parameters
    ----------
    a : array_like
        Array to add rolling window to.
    window : int, default=1
        Size of rolling window.
    step : int, default=1
        Size of step between rolling windows.
    axis : int, default=-1
        Axis to take the rolling window over.

    Returns
    -------
    array
        Array that is a view of the original array with an added dimension
        of the size of the given window at axis + 1.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    ::

        >>> x = np.arange(10).reshape((2, 5))
        >>> rolling_window(x, 3)
        array([[[0, 1, 2], [1, 2, 3], [2, 3, 4]],
               [[5, 6, 7], [6, 7, 8], [7, 8, 9]]])

    Calculate rolling mean of last dimension::

        >>> np.mean(rolling_window(x, 3), -1)
        array([[ 1.,  2.,  3.],
               [ 6.,  7.,  8.]])

    """
    if window < 1:
        raise ValueError("`window` must be at least 1.")
    if window > a.shape[axis]:
        raise ValueError("`window` is too long.")
    if step < 1:
        raise ValueError("`step` must be at least 1.")
    axis = axis % a.ndim
    array_module = da if isinstance(a, da.Array) else np
    steps = tuple(
        slice(None, None, step) if i == axis else slice(None) for i in range(a.ndim)
    )

    def _rolling_window(array):
        return array_module.moveaxis(
            array_module.lib.stride_tricks.sliding_window_view(
                array,
                window_shape=window,
                axis=axis,
            )[steps],
            -1,
            axis + 1,
        )

    rw = _rolling_window(a)
    if isinstance(da.utils.meta_from_array(a), np.ma.MaskedArray):
        mask = _rolling_window(array_module.ma.getmaskarray(a))
        rw = array_module.ma.masked_array(rw, mask)
    return rw


def _attribute_equal(
    attr1: Any,
    attr2: Any,
) -> bool:
    """Compare two attribute values, including np arrays.

    If either attribute is a NumPy array, :func:`numpy.array_equal` is used, to
    avoid broadcastability errors in case of mismatches.
    """
    # TODO: at next major release replace uses of this with hexdigest
    #  comparisons, in alignment with iris.common.metadata (consider calling
    #  a routine in iris.common.metadata).
    if isinstance(attr1, np.ndarray) or isinstance(attr2, np.ndarray):
        return np.array_equal(attr1, attr2)
    else:
        return attr1 == attr2


def _masked_array_equal(
    array1: np.ndarray,
    array2: np.ndarray,
    equal_nan: bool,
) -> np.ndarray:
    """Return whether two, possibly masked, arrays are equal."""
    mask1 = ma.getmask(array1)
    mask2 = ma.getmask(array2)

    # Compare mask equality.
    if mask1 is ma.nomask and mask2 is ma.nomask:
        eq = True
    elif mask1 is ma.nomask:
        eq = not mask2.any()
    elif mask2 is ma.nomask:
        eq = not mask1.any()
    else:
        eq = np.array_equal(mask1, mask2)

    if not eq:
        eqs = np.zeros(array1.shape, dtype=bool)
    else:
        # Compare data equality.
        if not (mask1 is ma.nomask or mask2 is ma.nomask):
            # Ignore masked data.
            ignore = mask1
        else:
            ignore = None

        if equal_nan:
            # Ignore data that is np.nan in both arrays.
            nanmask = np.isnan(array1) & np.isnan(array2)
            if ignore is None:
                ignore = nanmask
            else:
                ignore |= nanmask

        try:
            eqs = ma.getdata(array1) == ma.getdata(array2)
        except ValueError:
            # In case of broadcasting errors.
            eqs = np.zeros(array1.shape, dtype=bool)

        if ignore is not None:
            eqs = np.where(ignore, True, eqs)

    return eqs


def array_equal(array1, array2, withnans: bool = False) -> bool:
    """Return whether two arrays have the same shape and elements.

    Parameters
    ----------
    array1, array2 : array-like
        Args to be compared, normalised if necessary with :func:`np.asarray`.
    withnans : default=False
        When unset (default), the result is False if either input contains NaN
        points.  This is the normal floating-point arithmetic result.
        When set, return True if inputs contain the same value in all elements,
        _including_ any NaN values.

    Notes
    -----
    This provides similar functionality to :func:`numpy.array_equal`, but
    will compare arrays as unequal when their masks differ and has
    additional support for arrays of strings and NaN-tolerant operation.

    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.
    """

    def normalise_array(array):
        if not isinstance(array, np.ndarray | da.Array):
            array = np.asanyarray(array)
        return array

    array1, array2 = normalise_array(array1), normalise_array(array2)

    floating_point_arrays = array1.dtype.kind == "f" or array2.dtype.kind == "f"
    if (array1 is array2) and (withnans or not floating_point_arrays):
        return True

    if not floating_point_arrays:
        withnans = False

    eq = array1.shape == array2.shape
    if eq:
        if is_lazy_data(array1) or is_lazy_data(array2):
            # Use a separate map and reduce operation to avoid running out of memory.
            ndim = array1.ndim
            indices = tuple(range(ndim))
            eq = da.blockwise(
                _masked_array_equal,
                indices,
                array1,
                indices,
                array2,
                indices,
                dtype=bool,
                meta=np.empty((0,) * ndim, dtype=bool),
                equal_nan=withnans,
            ).all()
        else:
            eq = _masked_array_equal(array1, array2, equal_nan=withnans).all()

    return bool(eq)


def approx_equal(a, b, max_absolute_error=1e-10, max_relative_error=1e-10):
    """Check if two numbers are almost equal.

    Returns whether two numbers are almost equal, allowing for the finite
    precision of floating point numbers.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    .. deprecated:: 3.2.0

       Instead use :func:`math.isclose`. For example, rather than calling
       ``approx_equal(a, b, max_abs, max_rel)`` replace with ``math.isclose(a,
       b, max_rel, max_abs)``. Note that :func:`~math.isclose` will return True
       if the actual error equals the maximum, whereas :func:`util.approx_equal`
       will return False.

    """
    wmsg = (
        "iris.util.approx_equal has been deprecated and will be removed, "
        "please use math.isclose instead."
    )
    warn_deprecated(wmsg)

    # Deal with numbers close to zero
    if abs(a - b) < max_absolute_error:
        return True
    # Ensure we get consistent results if "a" and "b" are supplied in the
    # opposite order.
    max_ab = max([a, b], key=abs)
    relative_error = abs(a - b) / max_ab
    return relative_error < max_relative_error


def between(lh, rh, lh_inclusive=True, rh_inclusive=True):
    """Provide convenient way of defining a 3 element inequality.

    Such as ``a < number < b``.

    Parameters
    ----------
    lh :
        The left hand element of the inequality.
    rh :
        The right hand element of the inequality.
    lh_inclusive : bool, default=True
        Affects the left hand comparison operator to use in the inequality.
        True for ``<=`` false for ``<``. Defaults to True.
    rh_inclusive : bool, default=True
        Same as lh_inclusive but for right hand operator.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    ::

        between_3_and_6 = between(3, 6)
        for i in range(10):
           print(i, between_3_and_6(i))


        between_3_and_6 = between(3, 6, rh_inclusive=False)
        for i in range(10):
           print(i, between_3_and_6(i))

    """
    if lh_inclusive and rh_inclusive:
        return lambda c: lh <= c <= rh
    elif lh_inclusive and not rh_inclusive:
        return lambda c: lh <= c < rh
    elif not lh_inclusive and rh_inclusive:
        return lambda c: lh < c <= rh
    else:
        return lambda c: lh < c < rh


def reverse(cube_or_array, coords_or_dims):
    """Reverse the cube or array along the given dimensions.

    Parameters
    ----------
    cube_or_array : :class:`iris.cube.Cube` or :class:`numpy.ndarray`
        The cube or array to reverse.
    coords_or_dims : int, str, :class:`iris.coords.Coord` or sequence of these
        Identify one or more dimensions to reverse.  If cube_or_array is a
        numpy array, use int or a sequence of ints, as in the examples below.
        If cube_or_array is a Cube, a Coord or coordinate name (or sequence of
        these) may be specified instead.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    ::

        >>> import numpy as np
        >>> a = np.arange(24).reshape(2, 3, 4)
        >>> print(a)
        [[[ 0  1  2  3]
          [ 4  5  6  7]
          [ 8  9 10 11]]
        <BLANKLINE>
         [[12 13 14 15]
          [16 17 18 19]
          [20 21 22 23]]]
        >>> print(reverse(a, 1))
        [[[ 8  9 10 11]
          [ 4  5  6  7]
          [ 0  1  2  3]]
        <BLANKLINE>
         [[20 21 22 23]
          [16 17 18 19]
          [12 13 14 15]]]
        >>> print(reverse(a, [1, 2]))
        [[[11 10  9  8]
          [ 7  6  5  4]
          [ 3  2  1  0]]
        <BLANKLINE>
         [[23 22 21 20]
          [19 18 17 16]
          [15 14 13 12]]]

    """
    from iris.cube import Cube

    index = [slice(None, None)] * cube_or_array.ndim

    if isinstance(coords_or_dims, Cube):
        raise TypeError(
            "coords_or_dims must be int, str, coordinate or "
            "sequence of these.  Got cube."
        )

    if isinstance(coords_or_dims, str) or not isinstance(coords_or_dims, Iterable):
        coords_or_dims = [coords_or_dims]

    axes = set()
    for coord_or_dim in coords_or_dims:
        if isinstance(coord_or_dim, int):
            axes.add(coord_or_dim)
        elif isinstance(cube_or_array, np.ndarray):
            raise TypeError("To reverse an array, provide an int or sequence of ints.")
        else:
            try:
                axes.update(cube_or_array.coord_dims(coord_or_dim))
            except AttributeError:
                raise TypeError(
                    "coords_or_dims must be int, str, coordinate or sequence of these."
                )

    axes = np.array(list(axes), ndmin=1)
    if axes.ndim != 1 or axes.size == 0:
        raise ValueError(
            "Reverse was expecting a single axis or a 1d array of axes, got %r" % axes
        )
    if np.min(axes) < 0 or np.max(axes) > cube_or_array.ndim - 1:
        raise ValueError(
            "An axis value out of range for the number of "
            "dimensions from the given array (%s) was received. "
            "Got: %r" % (cube_or_array.ndim, axes)
        )

    for axis in axes:
        index[axis] = slice(None, None, -1)

    return cube_or_array[tuple(index)]


def monotonic(array, strict=False, return_direction=False):
    """Return whether the given 1d array is monotonic.

    Note that, the array must not contain missing data.

    Parameters
    ----------
    strict : bool, default=False
        Flag to enable strict monotonic checking.
    return_direction : bool, default=False
        Flag to change return behaviour to return
        (monotonic_status, direction). Direction will be 1 for positive
        or -1 for negative. The direction is meaningless if the array is
        not monotonic.

    Returns
    -------
    bool
        Whether the array was monotonic.  If the return_direction flag was given
        then the returned value will be: ``(monotonic_status, direction)``.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    if array.ndim != 1 or len(array) <= 1:
        raise ValueError(
            "The array to check must be 1 dimensional and have more than 1 element."
        )

    if ma.isMaskedArray(array) and ma.count_masked(array) != 0:
        raise ValueError("The array to check contains missing data.")

    # Identify the directions of the largest/most-positive and
    # smallest/most-negative steps.
    d = np.diff(array)

    sign_max_d = np.sign(np.max(d))
    sign_min_d = np.sign(np.min(d))

    if strict:
        monotonic = sign_max_d == sign_min_d and sign_max_d != 0
    else:
        monotonic = (
            (sign_min_d < 0 and sign_max_d <= 0)
            or (sign_max_d > 0 and sign_min_d >= 0)
            or (sign_min_d == sign_max_d == 0)
        )

    if return_direction:
        if sign_max_d == 0:
            direction = sign_min_d
        else:
            direction = sign_max_d

        return monotonic, direction

    return monotonic


def column_slices_generator(full_slice, ndims):
    """Return a dictionary mapping old data dimensions to new.

    Given a full slice full of tuples, return a dictionary mapping old
    data dimensions to new and a generator which gives the successive
    slices needed to index correctly (across columns).

    This routine deals with the special functionality for tuple based
    indexing e.g. [0, (3, 5), :, (1, 6, 8)] by first providing a slice
    which takes the non tuple slices out first i.e. [0, :, :, :] then
    subsequently iterates through each of the tuples taking out the
    appropriate slices i.e. [(3, 5), :, :] followed by [:, :, (1, 6, 8)]

    This method was developed as numpy does not support the direct
    approach of [(3, 5), : , (1, 6, 8)] for column based indexing.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    list_of_slices = []

    # Map current dimensions to new dimensions, or None
    dimension_mapping = {None: None}
    _count_current_dim = 0
    for i, i_key in enumerate(full_slice):
        if isinstance(i_key, (int, np.integer)):
            dimension_mapping[i] = None
        else:
            dimension_mapping[i] = _count_current_dim
            _count_current_dim += 1

    # Get all of the dimensions for which a tuple of indices were provided
    # (numpy.ndarrays are treated in the same way tuples in this case)
    def is_tuple_style_index(key):
        return isinstance(key, tuple) or (isinstance(key, np.ndarray) and key.ndim == 1)

    tuple_indices = [i for i, key in enumerate(full_slice) if is_tuple_style_index(key)]

    # stg1: Take a copy of the full_slice specification, turning all tuples
    # into a full slice
    if tuple_indices != list(range(len(full_slice))):
        first_slice = list(full_slice)
        for tuple_index in tuple_indices:
            first_slice[tuple_index] = slice(None, None)
        # turn first_slice back into a tuple ready for indexing
        first_slice = tuple(first_slice)

        list_of_slices.append(first_slice)

    # stg2 iterate over each of the tuples
    for tuple_index in tuple_indices:
        # Create a list with the indices to span the whole data array that we
        # currently have
        spanning_slice_with_tuple = [slice(None, None)] * _count_current_dim
        # Replace the slice(None, None) with our current tuple
        spanning_slice_with_tuple[dimension_mapping[tuple_index]] = full_slice[
            tuple_index
        ]

        # if we just have [(0, 1)] turn it into [(0, 1), ...] as this is
        # Numpy's syntax.
        if len(spanning_slice_with_tuple) == 1:
            spanning_slice_with_tuple.append(Ellipsis)

        spanning_slice_with_tuple = tuple(spanning_slice_with_tuple)

        list_of_slices.append(spanning_slice_with_tuple)

    # return the dimension mapping and a generator of slices
    return dimension_mapping, iter(list_of_slices)


def _build_full_slice_given_keys(keys, ndim):
    """Build an equivalent tuple of keys which span ndims.

    Given the keys passed to a __getitem__ call, build an equivalent
    tuple of keys which span ndims.

    """
    # Ensure that we always have a tuple of keys
    if not isinstance(keys, tuple):
        keys = tuple([keys])

    # catch the case where an extra Ellipsis has been provided which can be
    # discarded iff len(keys)-1 == ndim
    if len(keys) - 1 == ndim and Ellipsis in filter(
        lambda obj: not isinstance(obj, np.ndarray), keys
    ):
        keys = list(keys)
        is_ellipsis = [key is Ellipsis for key in keys]
        keys.pop(is_ellipsis.index(True))
        keys = tuple(keys)

    # for ndim >= 1 appending a ":" to the slice specification is allowable,
    # remove this now
    if len(keys) > ndim and ndim != 0 and keys[-1] == slice(None, None):
        keys = keys[:-1]

    if len(keys) > ndim:
        raise IndexError(
            "More slices requested than dimensions. Requested "
            "%r, but there were only %s dimensions." % (keys, ndim)
        )

    # For each dimension get the slice which has been requested.
    # If no slice provided, then default to the whole dimension
    full_slice = [slice(None, None)] * ndim

    for i, key in enumerate(keys):
        if key is Ellipsis:
            # replace any subsequent Ellipsis objects in keys with
            # slice(None, None) as per Numpy
            keys = keys[:i] + tuple(
                [slice(None, None) if key is Ellipsis else key for key in keys[i:]]
            )

            # iterate over the remaining keys in reverse to fill in
            # the gaps from the right hand side
            for j, key in enumerate(keys[:i:-1]):
                full_slice[-j - 1] = key

            # we've finished with i now so stop the iteration
            break
        else:
            full_slice[i] = key

    # remove any tuples on dimensions, turning them into numpy array's for
    # consistent behaviour
    full_slice = tuple(
        [
            np.array(key, ndmin=1) if isinstance(key, tuple) else key
            for key in full_slice
        ]
    )
    return full_slice


def _slice_data_with_keys(data, keys, shape=None):
    """Index an array-like object as "data[keys]", with orthogonal indexing.

    Parameters
    ----------
    data : array-like
        Array to index.
    keys : list
        List of indexes, as received from a __getitem__ call.
    shape : tuple, optional
        Tuple of dimension lengths. Only used when wanting
        dim_maps, but no data i.e. in dataless operations.

    Returns
    -------
    dim_map : dict
        A dimension map, as returned by :func:`column_slices_generator`.
        i.e. "dim_map[old_dim_index]" --> "new_dim_index" or None.
    data_region : array-like
        The sub-array.

    Notes
    -----
    This enforces an orthogonal interpretation of indexing, which means that
    both 'real' (numpy) arrays and other array-likes index in the same way,
    instead of numpy arrays doing 'fancy indexing'.

    .. note::

        Avoids copying the data, where possible.

    """
    # Combines the use of _build_full_slice_given_keys and
    # column_slices_generator.
    # By slicing on only one index at a time, this also mostly avoids copying
    # the data, except some cases when a key contains a list of indices.
    if data is not None:
        shape = data.shape
    elif shape is None:
        raise TypeError("Dataless slicing requires shape.")
    n_dims = len(shape)
    full_slice = _build_full_slice_given_keys(keys, n_dims)
    dims_mapping, slices_iter = column_slices_generator(full_slice, n_dims)

    if data is not None:
        for this_slice in slices_iter:
            data = data[this_slice]
            if data.ndim > 0 and min(data.shape) < 1:
                # Disallow slicings where a dimension has no points, like "[5:5]".
                raise IndexError("Cannot index with zero length slice.")
    else:
        if not isinstance(keys, tuple):
            keys = tuple([keys])
        for key in keys:
            if isinstance(key, slice):
                if (
                    len(shape) > 0
                    and (key.start and key.stop)
                    and key.start == key.stop
                ):
                    raise IndexError("Cannot index with zero length slice.")

    return dims_mapping, data


def _wrap_function_for_method(function, docstring=None):
    """Return a wrapper function modified to be suitable for use as a method.

    The wrapper function renames the first argument as "self" and allows
    an alternative docstring, thus allowing the built-in help(...)
    routine to display appropriate output.

    """
    # Generate the Python source for the wrapper function.
    # NB. The first argument is replaced with "self".
    args, varargs, varkw, defaults = inspect.getargspec(function)
    if defaults is None:
        basic_args = ["self"] + args[1:]
        default_args = []
        simple_default_args = []
    else:
        cutoff = -len(defaults)
        basic_args = ["self"] + args[1:cutoff]
        default_args = ["%s=%r" % pair for pair in zip(args[cutoff:], defaults)]
        simple_default_args = args[cutoff:]
    var_arg = [] if varargs is None else ["*" + varargs]
    var_kw = [] if varkw is None else ["**" + varkw]
    arg_source = ", ".join(basic_args + default_args + var_arg + var_kw)
    simple_arg_source = ", ".join(basic_args + simple_default_args + var_arg + var_kw)
    source = "def %s(%s):\n    return function(%s)" % (
        function.__name__,
        arg_source,
        simple_arg_source,
    )

    # Compile the wrapper function
    # NB. There's an outstanding bug with "exec" where the locals and globals
    # dictionaries must be the same if we're to get closure behaviour.
    my_locals = {"function": function}
    exec(source, my_locals, my_locals)

    # Update the docstring if required, and return the modified function
    wrapper = my_locals[function.__name__]
    if docstring is None:
        wrapper.__doc__ = function.__doc__
    else:
        wrapper.__doc__ = docstring
    return wrapper


class _MetaOrderedHashable(ABCMeta):
    """Ensures that non-abstract subclasses are given a default __init__ method.

    A metaclass that ensures that non-abstract subclasses of _OrderedHashable
    without an explicit __init__ method are given a default __init__ method
    with the appropriate method signature.

    Also, an _init method is provided to allow subclasses with their own
    __init__ constructors to initialise their values via an explicit method
    signature.

    NB. This metaclass is used to construct the _OrderedHashable class as well
    as all its subclasses.

    """

    def __new__(cls, name, bases, namespace):
        # We only want to modify concrete classes that have defined the
        # "_names" property.
        if "_names" in namespace and not getattr(
            namespace["_names"], "__isabstractmethod__", False
        ):
            args = ", ".join(namespace["_names"])

            # Ensure the class has a constructor with explicit arguments.
            if "__init__" not in namespace:
                # Create a default __init__ method for the class
                method_source = (
                    "def __init__(self, %s):\n "
                    "self._init_from_tuple((%s,))" % (args, args)
                )
                exec(method_source, namespace)

            # Ensure the class has a "helper constructor" with explicit
            # arguments.
            if "_init" not in namespace:
                # Create a default _init method for the class
                method_source = (
                    "def _init(self, %s):\n self._init_from_tuple((%s,))" % (args, args)
                )
                exec(method_source, namespace)

        return super().__new__(cls, name, bases, namespace)


@functools.total_ordering
class _OrderedHashable(Hashable, metaclass=_MetaOrderedHashable):
    """Convenience class for creating "immutable", hashable, and ordered classes.

    Instance identity is defined by the specific list of attribute names
    declared in the abstract attribute "_names". Subclasses must declare the
    attribute "_names" as an iterable containing the names of all the
    attributes relevant to equality/hash-value/ordering.

    Initial values should be set by using ::
        self._init(self, value1, value2, ..)

    .. note::

        It's the responsibility of the subclass to ensure that the values of
        its attributes are themselves hashable.

    """

    @property
    @abstractmethod
    def _names(self):
        """Override this attribute to declare the names of all the attributes relevant.

        Override this attribute to declare the names of all the attributes
        relevant to the hash/comparison semantics.

        """
        pass

    def _init_from_tuple(self, values):
        for name, value in zip(self._names, values):
            object.__setattr__(self, name, value)

    def __repr__(self):
        class_name = type(self).__name__
        attributes = ", ".join(
            "%s=%r" % (name, value)
            for (name, value) in zip(self._names, self._as_tuple())
        )
        return "%s(%s)" % (class_name, attributes)

    def _as_tuple(self):
        return tuple(getattr(self, name) for name in self._names)

    # Prevent attribute updates

    def __setattr__(self, name, value):
        raise AttributeError("Instances of %s are immutable" % type(self).__name__)

    def __delattr__(self, name):
        raise AttributeError("Instances of %s are immutable" % type(self).__name__)

    # Provide hash semantics

    def _identity(self):
        return self._as_tuple()

    def __hash__(self):
        return hash(self._identity())

    def __eq__(self, other):
        return isinstance(other, type(self)) and self._identity() == other._identity()

    def __ne__(self, other):
        # Since we've defined __eq__ we should also define __ne__.
        return not self == other

    # Provide default ordering semantics

    def __lt__(self, other):
        if isinstance(other, _OrderedHashable):
            return self._identity() < other._identity()
        else:
            return NotImplemented


def create_temp_filename(suffix=""):
    """Return a temporary file name.

    Parameters
    ----------
    suffix : str, optional, default=""
        Filename extension.

    """
    temp_file = tempfile.mkstemp(suffix)
    os.close(temp_file[0])
    return temp_file[1]


def clip_string(the_str, clip_length=70, rider="..."):
    """Return clipped version of the string based on the specified clip length.

    Return a clipped version of the string based on the specified clip
    length and whether or not any graceful clip points can be found.

    If the string to be clipped is shorter than the specified clip
    length, the original string is returned.

    If the string is longer than the clip length, a graceful point (a
    space character) after the clip length is searched for. If a
    graceful point is found the string is clipped at this point and the
    rider is added. If no graceful point can be found, then the string
    is clipped exactly where the user requested and the rider is added.

    Parameters
    ----------
    the_str : str
        The string to be clipped.
    clip_length : int, default=70
        The length in characters that the input string should be clipped
        to. Defaults to a preconfigured value if not specified.
    rider : str, default="..."
        A series of characters appended at the end of the returned
        string to show it has been clipped. Defaults to a preconfigured
        value if not specified.

    Returns
    -------
    str
        The string clipped to the required length with a rider appended.
        If the clip length was greater than the original string, the
        original string is returned unaltered.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    if clip_length >= len(the_str) or clip_length <= 0:
        return the_str
    else:
        if the_str[clip_length].isspace():
            return the_str[:clip_length] + rider
        else:
            first_part = the_str[:clip_length]
            remainder = the_str[clip_length:]

            # Try to find a graceful point at which to trim i.e. a space
            # If no graceful point can be found, then just trim where the user
            # specified by adding an empty slice of the remainder ( [:0] )
            termination_point = remainder.find(" ")
            if termination_point == -1:
                termination_point = 0

            return first_part + remainder[:termination_point] + rider


def format_array(arr, edgeitems=3):
    """Create a new axis as the leading dimension of the cube.

    Returns the given array as a string, using the python builtin str
    function on a piecewise basis.

    Useful for xml representation of arrays.

    For customisations, use the :mod:`numpy.core.arrayprint` directly.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    max_line_len = 50

    result = np.array2string(
        arr,
        max_line_len,
        edgeitems=edgeitems,
        separator=", ",
        threshold=85,
    )

    return result


def new_axis(src_cube, scalar_coord=None, expand_extras=()):  # maybe not lazy
    """Create a new axis as the leading dimension of the cube.

    Create a new axis as the leading dimension of the cube, promoting a scalar
    coordinate if specified.

    Parameters
    ----------
    src_cube : :class:`iris.cube.Cube`
        Source cube on which to generate a new axis.
    scalar_coord : :class:`iris.coord.Coord` or str, optional
        Scalar coordinate to promote to a dimension coordinate.
    expand_extras : iterable, optional
        Auxiliary coordinates, ancillary variables and cell measures which will
        be expanded so that they map to the new dimension as well as the
        existing dimensions.

    Returns
    -------
    :class:`iris.cube.Cube`
        A new :class:`iris.cube.Cube` instance with one extra leading dimension
        (length 1). Chosen auxiliary coordinates, cell measures and ancillary
        variables will also be given an additional dimension, associated with
        the leading dimension of the cube.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    ::

        >>> cube.shape
        (360, 360)
        >>> ncube = iris.util.new_axis(cube, 'time')
        >>> ncube.shape
        (1, 360, 360)

    """

    def _reshape_data_array(data_manager):
        # Indexing numpy arrays requires loading deferred data here returning a
        # copy of the data with a new leading dimension.
        # If the data of the source cube (or values of the dimensional metadata
        # object) is a Masked Constant, it is changed here to a Masked Array to
        # allow the mask to gain an extra dimension with the data.
        if data_manager.has_lazy_data():
            new_data = data_manager.lazy_data()[None]
        else:
            if isinstance(data_manager.data, ma.core.MaskedConstant):
                new_data = ma.array([np.nan], mask=[True])
            else:
                new_data = data_manager.data[None]
        return new_data

    def _handle_dimensional_metadata(cube, dm_item, cube_add_method, expand_extras):
        cube_dims = dm_item.cube_dims(cube)
        if dm_item in expand_extras:
            if cube_dims == ():
                new_dm_item, new_dims = dm_item.copy(), 0
            else:
                new_dims = np.concatenate([(0,), np.array(cube_dims) + 1])
                new_values = _reshape_data_array(dm_item._values_dm)
                kwargs = dm_item.metadata._asdict()
                new_dm_item = dm_item.__class__(new_values, **kwargs)
                try:
                    if dm_item.has_bounds():
                        new_dm_item.bounds = _reshape_data_array(dm_item._bounds_dm)
                except AttributeError:
                    pass
        else:
            new_dims = np.array(cube_dims) + 1
            new_dm_item = dm_item.copy()

        cube_add_method(new_dm_item, new_dims)

    if scalar_coord is not None:
        scalar_coord = src_cube.coord(scalar_coord)
        try:
            src_cube.coord(scalar_coord, dim_coords=False)
        except iris.exceptions.CoordinateNotFoundError:
            emsg = scalar_coord.name() + " is already a dimension coordinate."
            raise ValueError(emsg)

        if not scalar_coord.shape == (1,):
            emsg = scalar_coord.name() + " is not a scalar coordinate."
            raise ValueError(emsg)

    expand_extras = [src_cube._dimensional_metadata(item) for item in expand_extras]

    new_cube = iris.cube.Cube(_reshape_data_array(src_cube._data_manager))
    new_cube.metadata = src_cube.metadata

    for coord in src_cube.dim_coords:
        coord_dims = np.array(src_cube.coord_dims(coord)) + 1
        new_cube.add_dim_coord(coord.copy(), coord_dims)

    for coord in src_cube.aux_coords:
        if scalar_coord and scalar_coord == coord:
            dim_coord = iris.coords.DimCoord.from_coord(coord)
            new_cube.add_dim_coord(dim_coord, 0)
        else:
            _handle_dimensional_metadata(
                src_cube, coord, new_cube.add_aux_coord, expand_extras
            )

    for cm in src_cube.cell_measures():
        _handle_dimensional_metadata(
            src_cube, cm, new_cube.add_cell_measure, expand_extras
        )

    for av in src_cube.ancillary_variables():
        _handle_dimensional_metadata(
            src_cube, av, new_cube.add_ancillary_variable, expand_extras
        )

    nonderived_coords = src_cube.dim_coords + src_cube.aux_coords
    coord_mapping = {id(old_co): new_cube.coord(old_co) for old_co in nonderived_coords}
    for factory in src_cube.aux_factories:
        new_factory = factory.updated(coord_mapping)
        new_cube.add_aux_factory(new_factory)

    return new_cube


def squeeze(cube):
    """Remove any dimension of length one.

    Remove any dimension of length one. If it has an associated DimCoord or
    AuxCoord, this becomes a scalar coord.

    Parameters
    ----------
    cube : :class:`iris.cube.Cube`
        Source cube to remove length 1 dimension(s) from.

    Returns
    -------
    :class:`iris.cube.Cube`
        A new :class:`iris.cube.Cube` instance without any dimensions of
        length 1.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    For example::

        >>> cube.shape
        (1, 360, 360)
        >>> ncube = iris.util.squeeze(cube)
        >>> ncube.shape
        (360, 360)

    """
    slices = [0 if cube.shape[dim] == 1 else slice(None) for dim in range(cube.ndim)]

    squeezed = cube[tuple(slices)]

    return squeezed


def file_is_newer_than(result_path, source_paths):
    """Determine if the 'result' file was modified last.

    Return whether the 'result' file has a later modification time than all of
    the 'source' files.

    If a stored result depends entirely on known 'sources', it need only be
    re-built when one of them changes.  This function can be used to test that
    by comparing file timestamps.

    Parameters
    ----------
    result_path : str
        The filepath of a file containing some derived result data.
    source_paths : str or iterable of str
        The path(s) to the original datafiles used to make the result.  May
        include wildcards and '~' expansions (like Iris load paths), but not
        URIs.

    Returns
    -------
    bool
        True if all the sources are older than the result, else False.
        If any of the file paths describes no existing files, an exception will
        be raised.

    Notes
    -----
    .. note::
        There are obvious caveats to using file timestamps for this, as correct
        usage depends on how the sources might change.  For example, a file
        could be replaced by one of the same name, but an older timestamp.

        If wildcards and '~' expansions are used, this introduces even more
        uncertainty, as then you cannot even be sure that the resulting list of
        file names is the same as the originals.  For example, some files may
        have been deleted or others added.

    .. note::
        The result file may often be a :mod:`pickle` file.  In that case, it
        also depends on the relevant module sources, so extra caution is
        required.  Ideally, an additional check on iris.__version__ is advised.

    """
    # Accept a string as a single source path
    if isinstance(source_paths, str):
        source_paths = [source_paths]
    # Fix our chosen timestamp function
    file_date = os.path.getmtime
    # Get the 'result file' time
    result_timestamp = file_date(result_path)
    # Get all source filepaths, with normal Iris.io load helper function
    source_file_paths = iris.io.expand_filespecs(source_paths)
    # Compare each filetime, for each spec, with the 'result time'
    for path in source_file_paths:
        source_timestamp = file_date(path)
        if source_timestamp >= result_timestamp:
            return False
    return True


def is_regular(coord):
    """Determine if the given coord is regular.

    Notes
    -----
    This function does not maintain laziness when called; it realises data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.
    """
    try:
        regular_step(coord)
    except iris.exceptions.CoordinateNotRegularError:
        return False
    except (TypeError, ValueError):
        return False
    return True


def regular_step(coord):
    """Return the regular step from a coord or fail.

    Notes
    -----
    This function does not maintain laziness when called; it realises data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    if coord.ndim != 1:
        raise iris.exceptions.CoordinateMultiDimError("Expected 1D coord")
    if coord.shape[0] < 2:
        raise ValueError("Expected a non-scalar coord")

    avdiff, regular = points_step(coord.points)
    if not regular:
        msg = "Coord %s is not regular" % coord.name()
        raise iris.exceptions.CoordinateNotRegularError(msg)
    return avdiff.astype(coord.points.dtype)


def regular_points(zeroth, step, count):
    """Make an array of regular points.

    Create an array of `count` points from `zeroth` + `step`, adding `step` each
    time. In float32 if this gives a sufficiently regular array (tested with
    points_step) and float64 if not.

    Parameters
    ----------
    zeroth : number
        The value *prior* to the first point value.
    step : number
        The numeric difference between successive point values.
    count : number
        The number of point values.

    Notes
    -----
    This function does maintain laziness when called; it doesn't realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.
    """

    def make_steps(dtype: np.dtype):
        start = np.add(zeroth, step, dtype=dtype)
        steps = np.multiply(step, np.arange(count), dtype=dtype)
        return np.add(start, steps, dtype=dtype)

    points = make_steps(np.float32)
    _, regular = iris.util.points_step(points)
    if not regular:
        points = make_steps(np.float64)
    return points


def points_step(points):
    """Determine whether `points` has a regular step.

    Parameters
    ----------
    points : numeric, array-like
        The sequence of values to check for a regular difference.

    Returns
    -------
    numeric, bool
        A tuple containing the average difference between values, and whether
        the difference is regular.

    Notes
    -----
    This function does not maintain laziness when called; it realises data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.
    """
    # Calculations only make sense with multiple points
    points = np.asanyarray(points)
    if points.size >= 2:
        diffs = np.diff(points)
        avdiff = np.mean(diffs)
        # TODO: This value for `rtol` is set for test_analysis to pass...
        regular = np.allclose(diffs, avdiff, rtol=0.001)
    else:
        avdiff = np.nan
        regular = True
    return avdiff, regular


def unify_time_units(cubes):
    """Perform an in-place conversion of the time units.

    Perform an in-place conversion of the time units of all time coords in the
    cubes in a given iterable. One common epoch is defined for each calendar
    found in the cubes to prevent units being defined with inconsistencies
    between epoch and calendar. During this process, all time coordinates have
    their data type converted to 64-bit floats to allow for smooth concatenation.

    Each epoch is defined from the first suitable time coordinate found in the
    input cubes.

    Parameters
    ----------
    cubes :
        An iterable containing :class:`iris.cube.Cube` instances.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    epochs = {}

    for cube in cubes:
        for time_coord in cube.coords():
            if time_coord.units.is_time_reference():
                time_coord.points = time_coord.core_points().astype("float64")
                if time_coord.bounds is not None:
                    time_coord.bounds = time_coord.core_bounds().astype("float64")
                epoch = epochs.setdefault(
                    time_coord.units.calendar, time_coord.units.origin
                )
                new_unit = cf_units.Unit(epoch, time_coord.units.calendar)
                time_coord.convert_units(new_unit)


def _is_circular(points, modulus, bounds=None):
    """Determine whether the provided points or bounds are circular.

    Determine whether the provided points or bounds are circular in nature
    relative to the modulus value.

    If the bounds are provided then these are checked for circularity rather
    than the points.

    Parameters
    ----------
    points : :class:`numpy.ndarray`
        :class:`numpy.ndarray` of point values.
    modulus :
        Circularity modulus value.
    bounds : :class:`numpy.ndarray`, optional
        :class:`numpy.ndarray` of bound values.

    Returns
    -------
    bool

    """
    circular = False
    if bounds is not None:
        # Set circular to True if the bounds ends are equivalent.
        first_bound = last_bound = None
        if bounds.ndim == 1 and bounds.shape[-1] == 2:
            first_bound = bounds[0] % modulus
            last_bound = bounds[1] % modulus
        elif bounds.ndim == 2 and bounds.shape[-1] == 2:
            first_bound = bounds[0, 0] % modulus
            last_bound = bounds[-1, 1] % modulus

        if first_bound is not None and last_bound is not None:
            circular = np.allclose(first_bound, last_bound, rtol=1.0e-5)
    else:
        # set circular if points are regular and last+1 ~= first
        if len(points) > 1:
            diffs = list(set(np.diff(points)))
            diff = np.mean(diffs)
            abs_tol = np.abs(diff * 1.0e-4)
            diff_approx_equal = np.max(np.abs(diffs - diff)) < abs_tol
            if diff_approx_equal:
                circular_value = (points[-1] + diff) % modulus
                try:
                    np.testing.assert_approx_equal(
                        points[0] % modulus, circular_value, significant=4
                    )
                    circular = True
                except AssertionError:
                    # TODO: I consider the following to be not needed with the modulus being used in the
                    # above check, but there are some tests that seem to rely on this behavior...
                    if points[0] == 0:
                        try:
                            np.testing.assert_approx_equal(
                                modulus, circular_value, significant=4
                            )
                            circular = True
                        except AssertionError:
                            pass
        else:
            # XXX - Inherited behaviour from NetCDF PyKE rules.
            # We need to decide whether this is valid!
            circular = points[0] >= modulus
    return circular


def promote_aux_coord_to_dim_coord(cube, name_or_coord):
    r"""Promote an auxiliary to a dimension coordinate on the cube.

    This AuxCoord must be associated with a single cube dimension. If the
    AuxCoord is associated with a dimension that already has a DimCoord, that
    DimCoord gets demoted to an AuxCoord.

    Parameters
    ----------
    cube :
        An instance of :class:`iris.cube.Cube`.
    name_or_coord :
        * \(a) An instance of :class:`iris.coords.AuxCoord`
        * \(b) the :attr:`standard_name`, :attr:`long_name`, or
          :attr:`var_name` of an instance of an instance of
          :class:`iris.coords.AuxCoord`.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    .. testsetup:: promote

        import iris
        from iris.coord_categorisation import add_year
        from iris.util import demote_dim_coord_to_aux_coord, promote_aux_coord_to_dim_coord
        cube = iris.load_cube(iris.sample_data_path("E1_north_america.nc"))
        cube.remove_coord("forecast_reference_time")
        cube.remove_coord("height")
        cube.attributes = {}
        cube.cell_methods = ()
        add_year(cube, "time")

    .. doctest:: promote

        >>> print(cube)
        air_temperature / (K)               (time: 240; latitude: 37; longitude: 49)
            Dimension coordinates:
                time                             x              -              -
                latitude                         -              x              -
                longitude                        -              -              x
            Auxiliary coordinates:
                forecast_period                  x              -              -
                year                             x              -              -
        >>> promote_aux_coord_to_dim_coord(cube, "year")
        >>> print(cube)
        air_temperature / (K)               (year: 240; latitude: 37; longitude: 49)
            Dimension coordinates:
                year                             x              -              -
                latitude                         -              x              -
                longitude                        -              -              x
            Auxiliary coordinates:
                forecast_period                  x              -              -
                time                             x              -              -

    """
    from iris.coords import Coord, DimCoord

    if isinstance(name_or_coord, str):
        aux_coord = cube.coord(name_or_coord)
    elif isinstance(name_or_coord, Coord):
        aux_coord = name_or_coord
    else:
        # Don't know how to handle this type
        msg = (
            "Don't know how to handle coordinate of type {}. "
            "Ensure all coordinates are of type str or "
            "iris.coords.Coord."
        )
        msg = msg.format(type(name_or_coord))
        raise TypeError(msg)

    if aux_coord in cube.dim_coords:
        # nothing to do
        return

    if aux_coord not in cube.aux_coords:
        msg = "Attempting to promote an AuxCoord ({}) which does not exist in the cube."
        msg = msg.format(aux_coord.name())
        raise ValueError(msg)

    coord_dim = cube.coord_dims(aux_coord)

    if len(coord_dim) != 1:
        msg = (
            "Attempting to promote an AuxCoord ({}) "
            "which is associated with {} dimensions."
        )
        msg = msg.format(aux_coord.name(), len(coord_dim))
        raise ValueError(msg)

    try:
        dim_coord = DimCoord.from_coord(aux_coord)
    except ValueError as valerr:
        msg = (
            "Attempt to promote an AuxCoord ({}) fails "
            "when attempting to create a DimCoord from the "
            "AuxCoord because: {}"
        )
        msg = msg.format(aux_coord.name(), str(valerr))
        raise ValueError(msg)

    old_dim_coord = cube.coords(dim_coords=True, contains_dimension=coord_dim[0])

    if len(old_dim_coord) == 1:
        demote_dim_coord_to_aux_coord(cube, old_dim_coord[0])

    # order matters here: don't want to remove
    # the aux_coord before have tried to make
    # dim_coord in case that fails
    cube.remove_coord(aux_coord)

    cube.add_dim_coord(dim_coord, coord_dim)


def demote_dim_coord_to_aux_coord(cube, name_or_coord):
    r"""Demote a dimension coordinate  on the cube to an auxiliary coordinate.

    The DimCoord is demoted to an auxiliary coordinate on the cube.
    The dimension of the cube that was associated with the DimCoord becomes
    anonymous.  The class of the coordinate is left as DimCoord, it is not
    recast as an AuxCoord instance.

    Parameters
    ----------
    cube :
        An instance of :class:`iris.cube.Cube`.
    name_or_coord :
        * \(a) An instance of :class:`iris.coords.DimCoord`
        * \(b) the :attr:`standard_name`, :attr:`long_name`, or
          :attr:`var_name` of an instance of an instance of
          :class:`iris.coords.DimCoord`.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    .. testsetup:: demote

        import iris
        from iris.coord_categorisation import add_year
        from iris.util import demote_dim_coord_to_aux_coord, promote_aux_coord_to_dim_coord
        cube = iris.load_cube(iris.sample_data_path("E1_north_america.nc"))
        cube.remove_coord("forecast_reference_time")
        cube.remove_coord("height")
        cube.attributes = {}
        cube.cell_methods = ()
        add_year(cube, "time")

    .. doctest:: demote

        >>> print(cube)
        air_temperature / (K)               (time: 240; latitude: 37; longitude: 49)
            Dimension coordinates:
                time                             x              -              -
                latitude                         -              x              -
                longitude                        -              -              x
            Auxiliary coordinates:
                forecast_period                  x              -              -
                year                             x              -              -
        >>> demote_dim_coord_to_aux_coord(cube, "time")
        >>> print(cube)
        air_temperature / (K)               (-- : 240; latitude: 37; longitude: 49)
            Dimension coordinates:
                latitude                        -              x              -
                longitude                       -              -              x
            Auxiliary coordinates:
                forecast_period                 x              -              -
                time                            x              -              -
                year                            x              -              -

    """
    from iris.coords import Coord

    if isinstance(name_or_coord, str):
        dim_coord = cube.coord(name_or_coord)
    elif isinstance(name_or_coord, Coord):
        dim_coord = name_or_coord
    else:
        # Don't know how to handle this type
        msg = (
            "Don't know how to handle coordinate of type {}. "
            "Ensure all coordinates are of type str or "
            "iris.coords.Coord."
        )
        msg = msg.format(type(name_or_coord))
        raise TypeError(msg)

    if dim_coord not in cube.dim_coords:
        # nothing to do
        return

    coord_dim = cube.coord_dims(dim_coord)

    cube.remove_coord(dim_coord)

    cube.add_aux_coord(dim_coord, coord_dim)


@functools.wraps(np.meshgrid)
def _meshgrid(*xi, **kwargs):
    """Ensure consistent meshgrid behaviour across numpy versions.

    @numpy v1.13, the dtype of each output n-D coordinate is the same as its
    associated input 1D coordinate. This is not the case prior to numpy v1.13,
    where the output dtype is cast up to its highest resolution, regardlessly.

    Reference: https://github.com/numpy/numpy/pull/5302

    """
    mxi = np.meshgrid(*xi, **kwargs)
    for i, (mxii, xii) in enumerate(zip(mxi, xi)):
        if mxii.dtype != xii.dtype:
            mxi[i] = mxii.astype(xii.dtype)
    return mxi


def find_discontiguities(cube, rel_tol=1e-5, abs_tol=1e-8):
    """Identify spatial discontiguities.

    Searches the 'x' and 'y' coord on the cube for discontiguities in the
    bounds array, returned as a boolean array (True for all cells which are
    discontiguous with the cell immediately above them or to their right).

    Parameters
    ----------
    cube : `iris.cube.Cube`
        The cube to be checked for discontinuities in its 'x' and 'y'
        coordinates. These coordinates must be 2D.
    rel_tol : float, default=1e-5
        The relative equality tolerance to apply in coordinate bounds
        checking.
    abs_tol : float, default=1e-8
        The absolute value tolerance to apply in coordinate bounds
        checking.

    Returns
    -------
    numpy.ndarray
        Boolean True/false map of which cells in the cube XY grid have
        discontiguities in the coordinate points array.

        This can be used as the input array for
        :func:`iris.util.mask_cube`.

    Notes
    -----
    This function does not maintain laziness when called; it realises data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    Examples
    --------
    ::

        # Find any unknown discontiguities in your cube's x and y arrays:
        discontiguities = iris.util.find_discontiguities(cube)

        # Pass the resultant boolean array to `iris.util.mask_cube`
        # with a cube slice; this will use the boolean array to mask
        # any discontiguous data points before plotting:
        masked_cube_slice = iris.util.mask_cube(cube[0], discontiguities)

        # Plot the masked cube slice:
        iplt.pcolormesh(masked_cube_slice)


    """
    lats_and_lons = [
        "latitude",
        "grid_latitude",
        "longitude",
        "grid_longitude",
    ]
    spatial_coords = [
        coord for coord in cube.aux_coords if coord.name() in lats_and_lons
    ]
    dim_err_msg = (
        "Discontiguity searches are currently only supported for "
        "2-dimensional coordinates."
    )
    if len(spatial_coords) != 2:
        raise NotImplementedError(dim_err_msg)

    # Check which dimensions are spanned by each coordinate.
    for coord in spatial_coords:
        if coord.ndim != 2:
            raise NotImplementedError(dim_err_msg)
        else:
            span = set(cube.coord_dims(coord))
        if not span:
            msg = "The coordinate {!r} doesn't span a data dimension."
            raise ValueError(msg.format(coord.name()))

    # Check that the 2d coordinate arrays are the same shape as each other
    if len(spatial_coords) == 2:
        assert spatial_coords[0].points.shape == spatial_coords[1].points.shape

    # Set up unmasked boolean array the same size as the coord points array:
    bad_points_boolean = np.zeros(spatial_coords[0].points.shape, dtype=bool)

    for coord in spatial_coords:
        _, (diffs_x, diffs_y) = coord._discontiguity_in_bounds(
            rtol=rel_tol, atol=abs_tol
        )

        bad_points_boolean[:, :-1] = np.logical_or(bad_points_boolean[:, :-1], diffs_x)
        # apply mask for y-direction discontiguities:
        bad_points_boolean[:-1, :] = np.logical_or(bad_points_boolean[:-1, :], diffs_y)
    return bad_points_boolean


def _mask_array(array, points_to_mask, in_place=False):
    """Apply masking to array where points_to_mask is True/non-zero.

    Designed to work with iris.analysis.maths._binary_op_common so array
    and points_to_mask will be broadcastable to each other.
    array and points_to_mask may be numpy or dask types (or one of each).

    If array is lazy then in_place is ignored: _math_op_common will use the
    returned value regardless of in_place, so we do not need to implement it
    here.  If in_place is True then array must be a
    :class:`numpy.ma.MaskedArray` or :class:`dask.array.Array`
    (must be a dask array if points_to_mask is lazy).

    """
    # Decide which array library to use.
    if is_lazy_data(points_to_mask) or is_lazy_data(array):
        al = da
        if not is_lazy_data(array) and in_place:
            # Non-lazy array and lazy mask should not come up for in_place
            # case, due to _binary_op_common handling added at #3790.
            raise TypeError("Cannot apply lazy mask in-place to a non-lazy array.")
        in_place = False

    elif in_place and not isinstance(array, ma.MaskedArray):
        raise TypeError("Cannot apply a mask in-place to a plain numpy array.")
    else:
        al = np

    points_to_mask = points_to_mask.astype(bool)

    # Treat any masked points on our mask as False.
    points_to_mask = al.ma.filled(points_to_mask, False)

    # Get broadcasted views of the arrays.  Note that broadcast_arrays does not
    # preserve masks, so we need to explicitly handle any existing mask on array.
    array_mask = al.ma.getmaskarray(array)

    array_data, array_mask, points_to_mask = al.broadcast_arrays(
        array, array_mask, points_to_mask
    )

    new_mask = al.logical_or(array_mask, points_to_mask)

    if in_place:
        array.mask = new_mask
        result = array  # Resolve uses returned value even if working in place.
    else:
        # Return a new, independent array.
        result = al.ma.masked_array(array_data.copy(), mask=new_mask)

    return result


@_lenient_client(services=SERVICES)
def mask_cube(cube, points_to_mask, in_place=False, dim=None):
    """Mask any cells in the cube's data array.

    Masks any cells in the cube's data array which correspond to cells marked
    ``True`` (or non zero) in ``points_to_mask``.  ``points_to_mask`` may be
    specified as a :class:`numpy.ndarray`, :class:`dask.array.Array`,
    :class:`iris.coords.Coord` or :class:`iris.cube.Cube`, following the same
    broadcasting approach as cube arithmetic (see :ref:`cube maths`).

    Parameters
    ----------
    cube : iris.cube.Cube
        Cube containing data that requires masking.
    points_to_mask : numpy.ndarray, dask.array.Array, iris.coords.Coord or iris.cube.Cube
        Specifies booleans (or ones and zeros) indicating which points will
        be masked.
    in_place : bool, default=False
        If `True`, masking is applied to the input cube.  Otherwise a copy is
        masked and returned.
    dim : int, optional
        If `points_to_mask` is a coord which does not exist on the cube,
        specify the dimension to which it should be mapped.

    Returns
    -------
    iris.cube.Cube
        A cube whose data array is masked at points specified by ``points_to_mask``.

    Notes
    -----
    If either ``cube`` or ``points_to_mask`` is lazy, the result will be lazy.

    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.


    """
    if in_place and not cube.has_lazy_data():
        # Ensure cube data is masked type so we can work on it in-place.
        cube.data = ma.asanyarray(cube.data)
        mask_function = functools.partial(_mask_array, in_place=True)
    else:
        mask_function = _mask_array

    input_metadata = cube.metadata
    result = iris.analysis.maths._binary_op_common(
        mask_function,
        "mask",
        cube,
        points_to_mask,
        cube.units,
        in_place=in_place,
        dim=dim,
        sanitise_metadata=False,
    )

    # Resolve combines the metadata from the two operands, but we want to
    # preserve the metadata from the (first) input cube.
    result.metadata = input_metadata

    if not in_place:
        return result


def equalise_attributes(cubes):
    """Delete cube attributes that are not identical over all cubes in a group.

    This function deletes any attributes which are not the same for all the
    given cubes.  The cubes will then have identical attributes, and the
    removed attributes are returned.  The given cubes are modified in-place.

    Parameters
    ----------
    cubes : iterable of :class:`iris.cube.Cube`
        A collection of cubes to compare and adjust.

    Returns
    -------
    list
        A list of dicts holding the removed attributes.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.

    """
    # deferred import to avoid circularity problem
    from iris.common._split_attribute_dicts import (
        _convert_splitattrs_to_pairedkeys_dict,
    )

    cube_attrs = [cube.attributes for cube in cubes]

    # Convert all the input dictionaries to ones with 'paired' keys, so each key
    # becomes a pair, ('local'/'global', attribute-name), making them specific to each
    # "type", i.e. global or local.
    # This is needed to ensure that afterwards all cubes will have identical
    # attributes, E.G. it treats an attribute which is global on one cube and local
    # on another as *not* the same.  This is essential to its use in making merges work.
    #
    # This approach does also still function with "ordinary" dictionaries, or
    # :class:`iris.common.mixin.LimitedAttributeDict`, though somewhat inefficiently,
    # so the routine works on *other* objects bearing attributes, i.e. not just Cubes.
    # That is also important since the original code allows that (though the docstring
    # does not admit it).
    cube_attrs = [_convert_splitattrs_to_pairedkeys_dict(dic) for dic in cube_attrs]

    # Work out which attributes are identical across all the cubes.
    common_keys = list(cube_attrs[0].keys())
    keys_to_remove = set(common_keys)
    for attrs in cube_attrs[1:]:
        cube_keys = list(attrs.keys())
        keys_to_remove.update(cube_keys)

        def eq(key):
            try:
                return np.all(attrs[key] == cube_attrs[0][key])
            except ValueError as err:
                message = f"Error comparing {key} attributes: {err}"
                raise ValueError(message)

        common_keys = [key for key in common_keys if (key in cube_keys and eq(key))]
    keys_to_remove.difference_update(common_keys)

    # Convert back from the resulting 'paired' keys set, extracting just the
    # attribute-name parts, as a set of names to be discarded.
    # Note: we don't care any more what type (global/local) these were :  we will
    # simply remove *all* attributes with those names.
    keys_to_remove = set(key_pair[1] for key_pair in keys_to_remove)

    # Remove all the non-matching attributes.
    removed = []
    for cube in cubes:
        deleted_attributes = {
            key: cube.attributes.pop(key)
            for key in keys_to_remove
            if key in cube.attributes
        }
        removed.append(deleted_attributes)

    return removed


def is_masked(array):
    """Equivalent to :func:`numpy.ma.is_masked`, but works for both lazy AND realised arrays.

    Parameters
    ----------
    array : :class:`numpy.Array` or :class:`dask.array.Array`
            The array to be checked for masks.

    Returns
    -------
    bool
        Whether or not the array has any masks.

    Notes
    -----
    This function maintains laziness when called; it does not realise data.
    See more at :doc:`/user_manual/explanation/real_and_lazy_data`.


    """
    if is_lazy_data(array):
        result = da.ma.getmaskarray(array).any().compute()
    else:
        result = ma.is_masked(array)
    return result


def _strip_metadata_from_dims(cube, dims):
    """Remove ancillary variables and cell measures that map to specific dimensions.

    Returns a cube copy with (possibly) some cell-measures and ancillary
    variables removed.

    To be used by operations that modify or remove dimensions.

    Note: does nothing to (aux)-coordinates.  Those would be handled explicitly
    by the calling operation.
    """
    reduced_cube = cube.copy()

    # Remove any ancillary variables that span the dimension(s) being collapsed
    for ancil in reduced_cube.ancillary_variables():
        ancil_dims = reduced_cube.ancillary_variable_dims(ancil)
        if set(dims).intersection(ancil_dims):
            reduced_cube.remove_ancillary_variable(ancil)

    # Remove any cell measures that span the dimension(s) being collapsed
    for cm in reduced_cube.cell_measures():
        cm_dims = reduced_cube.cell_measure_dims(cm)
        if set(dims).intersection(cm_dims):
            reduced_cube.remove_cell_measure(cm)

    return reduced_cube


def mask_cube_from_shapefile(
    cube: iris.cube.Cube,
    shape: shapely.Geometry,
    minimum_weight: float = 0.0,
    in_place: bool = False,
) -> iris.cube.Cube | None:
    """Mask all points in a cube that do not intersect a shapefile object.

    Parameters
    ----------
    cube : :class:`~iris.cube.Cube` object
        The :class:`~iris.cube.Cube` object to masked. Must be singular,
         rather than a :class:`~iris.cube.CubeList`.
    shape : Shapely.Geometry object
        A single `shape` of the area to remain unmasked on the ``cube``.
        If it a line object of some kind then minimum_weight will be ignored,
        because you cannot compare the area of a 1D line and 2D Cell.
    minimum_weight : float , default=0.0
        A number between 0-1 describing what % of a cube cell area must
        the shape overlap to include it.
    in_place : bool, default=False
        Whether to mask the ``cube`` in-place or return a newly masked ``cube``.
        Defaults to False.

    Returns
    -------
    iris.Cube
        A masked version of the input cube, if in_place is False.

    Warnings
    --------
    This function requires additional dependencies:
    `rasterio <https://rasterio.readthedocs.io/en/stable/>`_
    and `affine <https://affine.readthedocs.io/en/latest/>`_.

    See Also
    --------
    :func:`~iris.util.mask_cube`
        Mask any cells in the cube’s data array.
    :func:`~iris.util.mask_cube_from_shape`
        Mask all points in a cube that do not intersect a shape object.

    Notes
    -----
    .. deprecated:: 3.14

        :func:`mask_cube_from_shapefile` function is scheduled for removal in a
        future release, being replaced by :func:`iris.util.mask_cube_from_shape`,
        which offers richer shape handling.
    """
    message = (
        "iris.util.mask_cube_from_shapefile has been deprecated, and will be removed in a "
        "future release. Please use iris.util.mask_cube_from_shape instead."
    )
    warn_deprecated(message)

    # Make depreciated function defaults:
    # https://github.com/SciTools/iris/blob/fa6d61dd5f358c9e6b585a132cc213acebf95b70/lib/iris/_shapefiles.py#L142C18-L144C6
    from iris.analysis.cartography import DEFAULT_SPHERICAL_EARTH_RADIUS

    shape_crs = iris.coord_systems.GeogCS(
        DEFAULT_SPHERICAL_EARTH_RADIUS
    ).as_cartopy_projection()
    # Call the new function `mask_cube_from_shape`with the same parameters.
    return mask_cube_from_shape(
        cube,
        shape,
        shape_crs=shape_crs,
        in_place=in_place,
        minimum_weight=minimum_weight,
    )


def mask_cube_from_shape(
    cube: iris.cube.Cube,
    shape: shapely.Geometry,
    shape_crs: cartopy.crs | pyproj.CRS = None,
    in_place: bool = False,
    minimum_weight: float = 0.0,
    all_touched: bool | None = None,
    invert: bool = False,
) -> iris.cube.Cube | None:
    """Mask all points in a cube that do not intersect a shape object.

    Mask a :class:`~iris.cube.Cube` with any shape object, (e.g. Natural Earth Shapefiles
    via ``cartopy``). Finds the overlap between the ``shape`` and the :class:`~iris.cube.Cube`
    and masks out any cells that *do not* intersect the shape.

    Shapes can be Polygons, Lines or Points, or their multi-part equivalents.

    By default, all cells touched by geometries are kept (equivalent to ``minimum_weight=0``).
    This behaviour can be changed by increasing the ``minimum_weight`` keyword argument or
    setting ``all_touched=False``, then only the only cells whose *centre* is within the
    polygon or that are selected by Bresenham’s line algorithm (for line type shapes) are kept.

    For points, ``minimum_weight`` is ignored, and the cell that intersects the point
    is kept.

    Parameters
    ----------
    cube : :class:`~iris.cube.Cube` object
        The :class:`~iris.cube.Cube` object to masked. Must be singular,
        rather than a :class:`~iris.cube.CubeList`.
    shape : shapely.Geometry object
        A single ``shape`` of the area to remain unmasked on the ``cube``.
        If it a line object of some kind then minimum_weight will be ignored,
        because you cannot compare the area of a 1D line and 2D Cell.
    shape_crs : cartopy.crs.CRS, default=None
        The coordinate reference system of the ``shape`` object.
    in_place : bool, default=False
        Whether to mask the ``cube`` in-place or return a newly masked ``cube``.
        Defaults to ``False``.
    minimum_weight : float, default=0.0
        A number between 0-1 describing what percentage of a cube cell area must the shape overlap to be masked.
        Only applied to polygon shapes.  If the shape is a line or point then this is ignored.
    all_touched : bool, default=None
        If ``True``, all cells touched by the shape are kept. If ``False``, only cells whose
        center is within the polygon or that are selected by Bresenham’s line algorithm
        (for line type shape) are kept. Note that ``minimum_weight`` and ``all_touched`` are
        mutually exclusive options: an error will be raised if a ``minimum_weight`` > 0 *and*
        ``all_touched`` is set to ``True``. This is because ``all_touched=True`` is equivalent
        to ``minimum_weight=0``.
    invert : bool, default=False
        If ``True``, the mask is inverted, meaning that cells that intersect the shape are masked out
        and cells that do not intersect the shape are kept. If ``False``, the mask is applied normally,
        meaning that cells that intersect the shape are kept and cells that do not intersect the shape
        are masked out.

    Returns
    -------
    iris.Cube
        A masked version of the input cube, if ``in_place`` is ``False``.

    Warnings
    --------
    For best masking results, both the cube **and** masking geometry should have a
    coordinate reference system (CRS) defined. Note that CRS of the masking geometry
    must be provided explicitly to this function (via ``shape_crs``), whereas the
    cube CRS is read from the cube itself. The cube **must** have a coord_system defined.

    Masking results will be most consistent when the cube and masking geometry have the same CRS.

    If a CRS is **not** provided for the the masking geometry, the CRS of the cube is assumed.

    This function requires additional dependencies: `rasterio <https://rasterio.readthedocs.io/en/stable/>`_
    and `affine <https://affine.readthedocs.io/en/latest/>`_.

    Because shape vectors are inherently Cartesian in nature, they contain no inherent
    understanding of the spherical geometry underpinning geographic coordinate systems.
    For this reason, **shapefiles or shape vectors that cross the antimeridian or poles
    are not supported by this function** to avoid unexpected masking behaviour.  For shapes
    that do cross these boundaries, this function expects the user to undertake fixes upstream
    of Iris, using tools like `GDAL <https://gdal.org/en/stable/programs/ogr2ogr.html>`_ or
    `antimeridian <https://github.com/gadomski/antimeridian>`_ to fix shape wrapping.

    See Also
    --------
    :func:`~iris.util.mask_cube`
        Mask any cells in the cube’s data array.

    Notes
    -----
    Iris does not handle the shape loading so it is agnostic to the source type of the shape.
    The shape can be loaded from an Esri shapefile, created using the
    `shapely <https://shapely.readthedocs.io/en/stable/>`_ library, or any other source that
    can be interpreted as a `shapely.Geometry <https://shapely.readthedocs.io/en/stable/geometry.html>`_
    object, such as shapes encoded in a geoJSON or KML file.

    Examples
    --------
    >>> import numpy as np
    >>> import shapely
    >>> from pyproj import CRS
    >>> from iris.util import mask_cube_from_shape

    Extract a rectangular region covering the UK from a stereographic projection cube:

    >>> cube = iris.load_cube(iris.sample_data_path("toa_brightness_stereographic.nc"))
    >>> shape = shapely.geometry.box(-10, 50, 2, 60) # box around the UK
    >>> wgs84 = CRS.from_epsg(4326) # WGS84 coordinate system
    >>> masked_cube = mask_cube_from_shape(cube, shape, wgs84)

    Note that there is no change in the dimensions of the masked cube, only in the mask
    applied to data values:

    >>> print(cube.summary(shorten=True))
    toa_brightness_temperature / (K)    (projection_y_coordinate: 160; projection_x_coordinate: 256)
    >>> print(f"Masked cells: {np.sum(cube.data.mask)} of {np.multiply(*cube.shape)}")
    Masked cells: 3152 of 40960
    >>> print(masked_cube.summary(shorten=True))
    toa_brightness_temperature / (K)    (projection_y_coordinate: 160; projection_x_coordinate: 256)
    >>> print(f"Masked cells: {sum(sum(masked_cube.data.mask))} of {np.multiply(*masked_cube.shape)}")
    Masked cells: 40062 of 40960

    Extract a trajectory by using a line shapefile:

    >>> from shapely import LineString
    >>> line = LineString([(-45, 40), (-28, 53), (-2, 55), (19, 45)])
    >>> masked_cube = mask_cube_from_shape(cube, line, wgs84)

    Standard shapely manipulations can be applied.  For example, to extract a trajectory
    with a 1 degree buffer around it:

    >>> buffer = line.buffer(1)
    >>> masked_cube = mask_cube_from_shape(cube, buffer, wgs84)

    You can load more complex shapes from other libraries. For example, to extract the
    Canadian provience of Ontario from a cube:

    >>> import cartopy.io.shapereader as shpreader
    >>> admin1 = shpreader.natural_earth(resolution='110m',
    ...                                  category='cultural',
    ...                                  name='admin_1_states_provinces_lakes')
    >>> admin1shp = shpreader.Reader(admin1).geometries()

    >>> cube = iris.load_cube(iris.sample_data_path("E1_north_america.nc"))
    >>> shape = shapely.geometry.box(-100,30, -80,40) # box between 30N-40N 100W-80W
    >>> wgs84 = CRS.from_epsg(4326)
    >>> masked_cube = mask_cube_from_shape(cube, shape, wgs84)

    """
    from iris._shapefiles import create_shape_mask

    shapefile_mask = create_shape_mask(
        geometry=shape,
        geometry_crs=shape_crs,
        cube=cube,
        minimum_weight=minimum_weight,
        all_touched=all_touched,
        invert=invert,
    )
    masked_cube = mask_cube(cube, shapefile_mask, in_place=in_place)
    if not in_place:
        return masked_cube
    return None


def equalise_cubes(
    cubes,
    apply_all=False,
    normalise_names=False,
    equalise_attributes=False,
    unify_time_units=False,
):
    """Modify a set of cubes to assist merge/concatenate operations.

    Various different adjustments can be applied to the input cubes, to remove
    differences which may prevent them from combining into larger cubes.  The requested
    "equalisation" operations are applied to each group of input cubes with matching
    cube metadata (names, units, attributes and cell-methods).

    Parameters
    ----------
    cubes : sequence of :class:`~iris.cube.Cube`
        The input cubes, in a list or similar.

    apply_all : bool, default=False
        Enable *all* the equalisation operations.

    normalise_names : bool, default=False
        When True, remove any redundant ``var_name`` and ``long_name`` properties,
        leaving only one ``standard_name``, ``long_name`` or ``var_name`` per cube.
        In this case, the adjusted names are also used when selecting input groups.

    equalise_attributes : bool, default=False
        When ``True``, apply an :func:`equalise_attributes` operation to each input
        group.  In this case, attributes are ignored when selecting input groups.

    unify_time_units : bool, default=False
        When True, apply the :func:`unify_time_units` operation to each input group.
        Note : while this may convert units of time reference coordinates, it does
        not affect the units of the cubes themselves.

    Returns
    -------
    :class:`~iris.cube.CubeList`
        A CubeList containing the original input cubes, modified as required (in-place)
        ready for merge or concatenate operations.

    Notes
    -----
    All the 'equalise' operations operate in a similar fashion, in that they identify
    and remove differences in a specific metadata element, altering metadata so that
    a merge or concatenate can potentially combine a group of cubes into a single
    result cube.

    The various 'equalise' operations are not applied to the entire input, but to
    groups of input cubes with the same ``cube.metadata``.

    The input cube groups also depend on the equalisation operation(s) selected :
    Operations which equalise a specific cube metadata element (names, units,
    attributes or cell-methods) exclude that element from the input grouping criteria.

    """
    from iris.common.metadata import CubeMetadata
    from iris.cube import CubeList

    if normalise_names or apply_all:
        # Rationalise all the cube names
        # Note: this option operates as a special case, independent of
        #  and *in advance of* the group selection
        # (hence, it affects the groups which other operations are applied to)
        for cube in cubes:
            if cube.standard_name:
                cube.long_name = None
                cube.var_name = None
            elif cube.long_name:
                cube.var_name = None

    # Snapshot the cube metadata elements which we use to identify input groups
    # TODO: we might want to sanitise practically comparable types here ?
    #  (e.g. large object arrays ??)
    cube_grouping_values = [
        {
            field: deepcopy(getattr(cube.metadata, field))
            for field in CubeMetadata._fields
        }
        for cube in cubes
    ]

    # Collect the selected operations which we are going to apply.
    equalisation_ops = []

    if equalise_attributes or apply_all:
        # get the function of the same name in this module
        equalisation_ops.append(globals()["equalise_attributes"])
        # Prevent attributes from distinguishing input groups
        for grouping_values in cube_grouping_values:
            grouping_values.pop("attributes")

    if unify_time_units or apply_all:
        # get the function of the same name in this module
        equalisation_ops.append(globals()["unify_time_units"])

    if not equalisation_ops:
        if not normalise_names:
            msg = (
                "'equalise_cubes' call does nothing, as no equalisation operations "
                "are enabled (neither `apply_all` nor any individual keywords set)."
            )
            warn(msg, category=iris.warnings.IrisUserWarning)

    else:
        # NOTE: if no "equalisation_ops", nothing more to do.
        # However, if 'unify-names' was done, we *already* modified cubes in-place.

        # Group the cubes into sets with the same 'grouping values'.
        # N.B. we *can't* use sets, or dictionary key checking, as our 'values' are not
        #  always hashable -- e.g. especially, array attributes.
        # I fear this can be inefficient (repeated array compare), but maybe unavoidable
        # TODO: might something nasty happen here if attributes contain weird stuff ??
        cubegroup_values = []
        cubegroup_cubes = []
        for cube, grouping_values in zip(cubes, cube_grouping_values):
            if grouping_values not in cubegroup_values:
                cubegroup_values.append(grouping_values)
                cubegroup_cubes.append([cube])
            else:
                i_at = cubegroup_values.index(grouping_values)
                cubegroup_cubes[i_at].append(cube)

        # Apply operations to the groups : in-place modifications on the cubes
        for group_cubes in cubegroup_cubes:
            for op in equalisation_ops:
                op(group_cubes)

    # Return a CubeList result = the *original* cubes, as modified
    result = CubeList(cubes)
    return result


def _print_xml(doc):
    """Print xml in a standard fashion.

    Modifies :meth: `xml.dom.minidom.Document.toprettyxml` to maintain backwards
    compatibilitiy with the way Iris expects arrays to be represented. Changes to
    xml introduced with https://github.com/python/cpython/pull/107947 mean that
    newlines in attributes are escaped by default. This reverts to the old behaviour
    by replacing the escaped newlines with proper newlines.

    Parameters
    ----------
    doc : :class: `xml.dom.minidom.Document`
        The xml document to be printed.

    Returns
    -------
    str
        Standard string representation of xml document.
    """
    result = doc.toprettyxml(indent="  ")
    return result.replace("&#10;", "\n")


def _combine_options_asdict(options: str | dict | None) -> dict:
    """Convert any valid combine options into an options dictionary."""
    from iris import COMBINE_POLICY

    if options is None:
        opts_dict = COMBINE_POLICY.settings()
    elif isinstance(options, dict):
        opts_dict = options
    elif isinstance(options, str):
        if options in COMBINE_POLICY.SETTINGS:
            opts_dict = COMBINE_POLICY.SETTINGS[options]
        else:
            msg = (
                "Unrecognised settings name : expected one of "
                f"{tuple(COMBINE_POLICY.SETTINGS)}."
            )
            raise ValueError(msg)
    else:
        msg = (  # type: ignore[unreachable]
            f"arg 'options' has type {type(options)!r}, "
            "expected one of (str | dict | None)"
        )
        raise ValueError(msg)  # type: ignore[unreachable]

    return opts_dict


def combine_cubes(
    cubes: List[Cube],
    options: str | dict | None = None,
    **kwargs,
) -> CubeList:
    """Combine cubes, according to "combine options".

    Applies a combination of :meth:`~iris.util.equalise_cubes`,
    :meth:`~iris.cube.CubeList.merge` and/or :meth:`~iris.cube.CubeList.concatenate`
    steps to the given cubes, as determined by the given settings (from `options` and
    `kwargs`).

    Parameters
    ----------
    cubes : list of :class:`~iris.cube.Cube`
        A list of cubes to combine.

    options : str or dict, optional
        Either a standard "combine settings" name, i.e. one of the
        :data:`iris.CombineOptions.SETTINGS_NAMES`, or a dictionary of
        settings options, as described for :class:`~iris.CombineOptions`.
        Defaults to the current :meth:`~iris.CombineOptions.settings` of the
        :data:`iris.COMBINE_POLICY`.

    kwargs : dict
        Individual option setting values, i.e. values for keys named in
        :data:`iris.CombineOptions.OPTION_KEYS`, as described for
        :meth:`~iris.CombineOptions.set`.  These take precedence over those set by the
        `options` arg.

    Returns
    -------
    :class:`~iris.cube.CubeList`

    Notes
    -----
        A ``support_multiple_references`` option will be accepted as valid, but will
        have *no* effect on :func:`combine_cubes` because this option only acts during
        load operations.


    Examples
    --------
    .. testsetup::

        import numpy as np
        from iris.cube import Cube, CubeList
        from iris.coords import DimCoord
        from iris.util import combine_cubes

        def testcube(timepts):
            cube = Cube(np.array(timepts))
            cube.add_dim_coord(
                DimCoord(timepts, standard_name="time", units="days since 1990-01-01"),
                0
            )
            return cube

        cubes = CubeList([testcube([1., 2]), testcube([13., 14, 15])])
        combinecubes_old_policysettings = iris.COMBINE_POLICY.settings()

    .. testcleanup::

        # restore old state to avoid upsetting other tests
        iris.COMBINE_POLICY.set(combinecubes_old_policysettings)

    >>> # Take a pair of sample cubes which can concatenate together
    >>> print(cubes)
    0: unknown / (unknown)                 (time: 2)
    1: unknown / (unknown)                 (time: 3)
    >>> print([cube.coord("time").points for cube in cubes])
    [array([1., 2.]), array([13., 14., 15.])]

    >>> # Show these do NOT combine with the "default" action, which only merges ..
    >>> print(combine_cubes(cubes))
    0: unknown / (unknown)                 (time: 2)
    1: unknown / (unknown)                 (time: 3)
    >>> # ... however, they **do** combine if you enable concatenation
    >>> print(combine_cubes(cubes, merge_concat_sequence="mc"))
    0: unknown / (unknown)                 (time: 5)
    >>> # ... which may be controlled by various means
    >>> iris.COMBINE_POLICY.set("recommended")
    >>> print(combine_cubes(cubes))
    0: unknown / (unknown)                 (time: 5)

    >>> # Also, show how a differing attribute will block cube combination
    >>> cubes[0].attributes["x"] = 3
    >>> print(combine_cubes(cubes))
    0: unknown / (unknown)                 (time: 2)
    1: unknown / (unknown)                 (time: 3)
    >>> # ... which can then be fixed by enabling attribute equalisation
    >>> with iris.COMBINE_POLICY.context(equalise_cubes_kwargs={"apply_all":True}):
    ...     print(combine_cubes(cubes))
    ...
    0: unknown / (unknown)                 (time: 5)

    >>> # .. BUT NOTE : this modifies the original input cubes
    >>> print(cubes[0].attributes.get("x"))
    None

    """
    from iris._combine import _combine_cubes

    opts_dict = _combine_options_asdict(options)
    if kwargs is not None:
        opts_dict = opts_dict.copy()  # avoid changing original
        opts_dict.update(kwargs)

    return _combine_cubes(cubes, opts_dict)


# Storage for the default gridcube coordinate system.
# This is actually always == GeogCs(iris.fileformats.pp.EARTH_RADIUS), but cannot be
#  setup on import due to circular import problems.
_DEFAULT_GRIDCUBE_CS = None


def make_gridcube(
    nx: int = 30,
    ny: int = 20,
    xlims: tuple[float | int, float | int] = (0.0, 360.0),
    ylims: tuple[float | int, float | int] = (-90.0, 90.0),
    *,
    x_points: ArrayLike | None = None,
    y_points: ArrayLike | None = None,
    coord_system: iris.coord_systems.CoordSystem | None = None,
) -> Cube:
    """Make a 2D sample cube with a specified XY grid.

    The cube is suitable as a regridding target, amongst other uses.
    It has one-dimensional X and Y coordinates, in a specific coordinate system.
    Both can be given either regularly spaced or irregular points.

    The cube is dataless, meaning that ``cube.data`` is ``None``, but data can easily be
    assigned if required.  See :ref:`dataless-cubes`.

    Parameters
    ----------
    nx : int, optional
        Number of points on the X axis. Defaults to 30.
    ny : int, optional
        Number of points on the Y axis. Defaults to 20.
    xlims : pair of floats or ints, optional
        End points of the X coordinate: (first, last).
        Defaults to (0., 360.).
    ylims : pair of floats or ints, optional
        End points of the Y coordinate: (first, last).
        Defaults to (-90., +90.).
    x_points : array-like, optional
        If not None, this sets the number and exact values of x points: in this case,
        `nx` and `xlims` are ignored.
        Defaults to None.
    y_points : array-like, optional
        If not None, this sets the number and exact values of y points: in this case,
        `ny` and `ylims` are ignored.
        Defaults to None.
    coord_system : iris.coord_system.CoordSystem, optional
        The coordinate system of the cube: also sets the coordinate system and
        ``standard_name`` s of the X and Y coordinates.
        Defaults to a :class:`iris.coord_systems.GeogCS` (i.e. spherical lat-lon), with
        a standard radius of :data:`iris.fileformats.pp.EARTH_RADIUS`.

    Returns
    -------
    cube: iris.cube.Cube
        A cube with the specified grid, but no data.

    Warnings
    --------
    If given, the `x_points` or `y_points` args define a DimCoord, and so must be
    one-dimensional, have at least 1 value, and be strictly monotonic
    (increasing or decreasing).

    """
    from iris.coords import DimCoord
    from iris.cube import Cube

    global _DEFAULT_GRIDCUBE_CS

    # float32 zero, to force minimum 'f4' floating point precision
    zero_f4 = np.asarray(
        0.0,
        dtype="f4",
    )

    def dimco(
        axis: str,  # 'x' or 'y'
        name: str,
        units: str,
        points: ArrayLike | None,
        lims: tuple[float | int, float | int],
        num: int,
        coord_system: iris.coord_systems.CoordSystem,
    ):
        """Build a dim-coord with given name+units`, from points or n-points + limits."""
        if points is not None:
            orig_points = points  # just for an error message
            ok = isinstance(points, Iterable)
            if ok:
                points = np.asarray(points)
                ok = points.ndim == 1 and points.size >= 1 and points.dtype.kind in "if"
            if ok:
                # Force to always floating-point, minimum 'f4' precision,
                # just for greater clarity.
                points = points + zero_f4

                if points.size > 1:
                    # Also (pre-)check monotonicity.
                    # Just to avoid a more confusing error when creating a DimCoord.
                    dp = np.diff(points)
                    ok = np.all(dp != 0) and np.all(np.sign(dp) == np.sign(dp[0]))
            if not ok:
                msg = (
                    f"Bad value for '{axis}_points' arg : {orig_points!s}. "
                    "Must be a monotonic 1-d array-like of at least 1 floats or ints."
                )
                raise ValueError(msg)

        else:
            # points is None : interpret n? / ?lims
            if not isinstance(num, int) or num < 1:  # type: ignore[redundant-expr]
                msg = f"Bad value for 'n{axis}' arg : {num}. Must be an integer >= 1."
                raise ValueError(msg)

            ok = isinstance(lims, Iterable)
            if ok:
                limsarr = np.asarray(lims)
                ok = limsarr.shape == (2,) and limsarr.dtype.kind in "if"
            if ok:
                # Force to always floating-point, minimum 'f4' precision.
                limsarr = limsarr + zero_f4
                ok = num == 1 or limsarr[0] != limsarr[1]

            if not ok:
                msg = (
                    f"Bad value for '{axis}lims' arg : {lims}. "
                    f"Must be a pair of floats or ints, different unless `n{axis}`=1."
                )
                raise ValueError(msg)

            # set points from n? / ?lims
            points = np.linspace(limsarr[0], limsarr[1], num)

        co = DimCoord(
            points, standard_name=name, units=units, coord_system=coord_system
        )
        return co

    if coord_system is None:
        if _DEFAULT_GRIDCUBE_CS is None:
            # This import needs to be dynamic, to avoid a circular import problem.
            from iris.fileformats.pp import EARTH_RADIUS

            _DEFAULT_GRIDCUBE_CS = GeogCS(EARTH_RADIUS)

        coord_system = _DEFAULT_GRIDCUBE_CS

    if isinstance(coord_system, GeogCS):
        x_name, y_name = "longitude", "latitude"
        units = "degrees"
    elif isinstance(coord_system, iris.coord_systems.RotatedGeogCS):
        x_name, y_name = "grid_longitude", "grid_latitude"
        units = "degrees"
    else:
        x_name, y_name = "projection_x_coordinate", "projection_y_coordinate"
        units = "m"

    xco = dimco("x", x_name, units, x_points, xlims, nx, coord_system=coord_system)
    yco = dimco("y", y_name, units, y_points, ylims, ny, coord_system=coord_system)
    cube = Cube(
        data=None,
        shape=(yco.shape[0], xco.shape[0]),
        long_name="grid_cube",
        dim_coords_and_dims=((yco, 0), (xco, 1)),
    )
    return cube


def array_checksum(data: ArrayLike) -> str:
    """Calculate a checksum for an array.

    Returns the crc32 checksum of the array data as a hex string.
    Masked data is filled with zeros before calculating to ensure
    that the checksum is not sensitive to unset values.

    Parameters
    ----------
    data : array-like
        The array to calculate the checksum for.

    Returns
    -------
    str :
        32 bit checksum hexstring, e.g. '0x1a2b3c4d'.
    """

    # Ensure consistent memory layout for checksums.
    def normalise(data):
        data = np.ascontiguousarray(data)
        if data.dtype.newbyteorder("<") != data.dtype:
            data = data.byteswap(False)
            data.dtype = data.dtype.newbyteorder("<")
        return data

    data = np.asanyarray(data)  # Make sure is a numpy array

    if ma.isMaskedArray(data):
        # Fill in masked values to avoid the checksum being
        # sensitive to unused numbers. Use a fixed value so
        # a change in fill_value doesn't affect the
        # checksum.
        crc = "0x%08x" % (zlib.crc32(normalise(data.filled(0))) & 0xFFFFFFFF,)
    else:
        crc = "0x%08x" % (zlib.crc32(normalise(data)) & 0xFFFFFFFF,)

    return crc


def array_summary(data: ArrayLike, edgeitems: int = 3, precision: int = 8) -> str:
    """Return a strictly formatted summarised view of an array (first and last N elements).

    Generates a string formatted summary of the array. The first and last `edgeitems` elements
    are printed out with strictly controlled formatting. Useful for summarising arrays in
    tests for comparing against known good outputs.

    Multi-dimensional arrays will be flattened prior to summarising.

    Parameters
    ----------
    data : array-like
        The array to summarise.

    edgeitems : int, optional
        The number of elements at the beginning and end of the array to format. Should be
        a positive value > 1. Defaults to 3.

    precision : int, optional
        The precision to use for floating point values. Defaults to 8.

    Returns
    -------
    str :
        A string formatted summary of the array.
    """
    edgeitems = max(abs(edgeitems), 1)
    precision = max(abs(precision), 0)

    data = np.asanyarray(data)  # Make sure is a numpy array
    if data.shape == ():
        data = np.asanyarray([data])  # Handle scalars

    isnumeric = np.issubdtype(data.dtype, np.number)

    def _get_format_str(data):
        """Return the format string for the datatype."""
        # default to empty formatting string (default python formatting)
        fmt = ""

        # for numeric types, explicitly set the formatter based on
        # type and size of number:
        if isnumeric:
            data = data[np.isfinite(data)]

            if data.size == 0:
                return ""  # no valid data

            abs_non_zero = np.absolute(data[data != 0])

            if abs_non_zero.size:
                abs_max = np.max(abs_non_zero)
                abs_min = np.min(abs_non_zero)

                exp_max_cutoff = 1e8
                exp_min_cutoff = 1e-4

                # If we have very large or very small numbers, prefer scientific
                # number formatting (e.g. 1.2e7)
                exp_mode = abs_max > exp_max_cutoff or abs_min < exp_min_cutoff
            else:
                exp_mode = False  # all data is zero

            if issubclass(data.dtype.type, np.floating):
                if exp_mode:
                    fmt = f".{precision}E"
                else:
                    fmt = f".{precision}f"
            elif issubclass(data.dtype.type, np.integer):
                if exp_mode:
                    fmt = f".{precision}E"
                else:
                    fmt = "d"
        # For all other types, use default python formatting
        return fmt

    def _format(value: Any) -> str:
        """Format a single array element in to a string."""
        if value is np.ma.masked:
            return "--"
        elif isnumeric and np.isnan(value):
            return "nan"
        elif isnumeric and np.isinf(value):
            if np.sign(value) < 0:
                return "-inf"
            return "inf"
        else:
            # apply the formatter
            s = f"{value:{fmt}}"
            if isnumeric and np.issubdtype(type(value), np.floating):
                s = s.rstrip("0")  # strip trailing zeros from floats
            elif isinstance(value, (str, bytes)):
                s = f"'{s}'"  # quote strings
            return s

    data = data.ravel()  # flatten multi-dimensional arrays

    if data.size > edgeitems * 2:
        summary = np.concatenate((data[:edgeitems], data[-edgeitems:]))
        fmt = _get_format_str(summary)
        s = (
            "["
            + ", ".join(_format(x) for x in summary[:edgeitems])
            + ", ..., "
            + ", ".join(_format(x) for x in summary[-edgeitems:])
            + "]"
        )
    else:
        fmt = _get_format_str(data)
        s = "[" + ", ".join(_format(x) for x in data) + "]"

    return s


_STRING_DTYPE_KINDS = ("O", "T", "U")


def _resolve_string_dtype(as_type: DTypeLike | None) -> np.dtype | None:
    if as_type is None:
        return None
    dtype = np.dtype(as_type)
    if dtype.kind not in _STRING_DTYPE_KINDS:
        msg = (
            "Expected a string dtype (kind 'O', 'T' or 'U') for 'as_type', "
            f"got {dtype!r}."
        )
        raise ValueError(msg)
    return dtype


def _convert_string_array(
    array: ArrayLike, dtype: np.dtype | None, fill_masked: str | None
) -> ArrayLike:
    """Cast and fill a single array, returning the same object if unchanged."""
    if array.dtype.kind not in _STRING_DTYPE_KINDS:
        return array

    result = array
    if dtype is not None and result.dtype != dtype:
        result = result.astype(dtype)

    if fill_masked is not None:
        # Lazy fixed-width dtypes may report a width of zero, which is skipped.
        itemsize = result.dtype.itemsize
        if result.dtype.kind == "U" and itemsize and len(fill_masked) > itemsize // 4:
            msg = (
                f"The fill value {fill_masked!r} is too long for dtype "
                f"{result.dtype!r}."
            )
            raise ValueError(msg)

        if is_masked_data(result):
            if is_lazy_data(result):
                result = da.ma.filled(result, fill_masked)
            else:
                result = ma.filled(result, fill_masked)

    return result


def _component_payload(component: Any) -> ArrayLike:
    from iris.coords import Coord

    if isinstance(component, Coord):
        return component.core_points()
    return component.core_data()


def _set_component_payload(component: Any, payload: ArrayLike) -> None:
    from iris.coords import Coord

    if isinstance(component, Coord):
        component.points = payload
    else:
        component.data = payload


def _convert_component(
    component: Any,
    dtype: np.dtype | None,
    fill_masked: str | None,
    in_place: bool,
) -> Any:
    """Convert a coord, cell measure or ancillary variable.

    Returns the same object if nothing changes. Otherwise, returns the
    component itself when ``in_place`` is set, or else a copy that shares
    unchanged metadata, bounds and mesh state with the original.
    """
    old = _component_payload(component)
    new = _convert_string_array(old, dtype, fill_masked)
    if new is old:
        return component

    if in_place:
        _set_component_payload(component, new)
        return component

    # Replacing the payload in the memo stops deepcopy from copying the old
    # values array. Bounds and other attributes are still copied.
    memo = {id(component._values_dm): DataManager(new)}
    return deepcopy(component, memo)


def _convert_cube(
    cube: Cube, dtype: np.dtype | None, fill_masked: str | None, in_place: bool
) -> Cube:
    """Convert a cube's data and components, returning the same object if unchanged."""
    from iris.cube import Cube

    old_data = cube.core_data()
    new_data = _convert_string_array(old_data, dtype, fill_masked)

    dim_pairs = [(coord, cube.coord_dims(coord)) for coord in cube.dim_coords]
    aux_pairs = [(coord, cube.coord_dims(coord)) for coord in cube.aux_coords]
    measure_pairs = [
        (measure, cube.cell_measure_dims(measure)) for measure in cube.cell_measures()
    ]
    ancillary_pairs = [
        (variable, cube.ancillary_variable_dims(variable))
        for variable in cube.ancillary_variables()
    ]

    if in_place:
        for component, _ in dim_pairs + aux_pairs + measure_pairs + ancillary_pairs:
            _convert_component(component, dtype, fill_masked, in_place=True)
        if new_data is not old_data:
            cube.data = new_data
        return cube

    # Each entry is (original, replacement, dims). Replacements are the
    # originals wherever nothing needed converting.
    def convert_group(pairs):
        return [
            (old, _convert_component(old, dtype, fill_masked, in_place=False), dims)
            for old, dims in pairs
        ]

    dim_results = convert_group(dim_pairs)
    aux_results = convert_group(aux_pairs)
    measure_results = convert_group(measure_pairs)
    ancillary_results = convert_group(ancillary_pairs)
    all_results = dim_results + aux_results + measure_results + ancillary_results

    if new_data is old_data and all(old is new for old, new, _ in all_results):
        return cube

    new_cube = Cube(
        new_data,
        dim_coords_and_dims=[(new, dims) for _, new, dims in dim_results],
        aux_coords_and_dims=[(new, dims) for _, new, dims in aux_results],
        cell_measures_and_dims=[(new, dims) for _, new, dims in measure_results],
        ancillary_variables_and_dims=[
            (new, dims) for _, new, dims in ancillary_results
        ],
    )
    new_cube.metadata = deepcopy(cube.metadata)

    # Derived coordinates must refer to the coordinate objects of the new cube.
    coord_mapping = {id(old): new for old, new, _ in dim_results + aux_results}
    for factory in cube.aux_factories:
        new_cube.add_aux_factory(factory.updated(coord_mapping))

    return new_cube


def convert_strings(
    cubes_or_components: (
        Cube
        | Coord
        | CellMeasure
        | AncillaryVariable
        | Iterable[Cube]
        | Iterable[Coord | CellMeasure | AncillaryVariable]
    ),
    as_type: DTypeLike | None = None,
    *,
    fill_masked: str | None = None,
    in_place: bool = False,
) -> (
    Cube
    | Coord
    | CellMeasure
    | AncillaryVariable
    | Iterable[Cube]
    | Iterable[Coord | CellMeasure | AncillaryVariable]
):
    r"""Convert string-valued arrays on cubes and their components.

    Processes the data of each :class:`~iris.cube.Cube`, the points of each
    :class:`~iris.coords.Coord`, and the data of each
    :class:`~iris.coords.CellMeasure` and :class:`~iris.coords.AncillaryVariable`.
    Metadata labels and factory-derived coordinates are not processed.

    Only arrays with dtype kind ``O``, ``T`` or ``U`` are converted. Arrays
    with other dtype kinds are passed through unchanged, even when *as_type*
    is set. Object arrays must contain only Python strings; their contents
    are not checked.

    Masked string arrays keep their masks unless *fill_masked* is given. When
    it is, masked elements are replaced and the result is a plain, unmasked
    array. Lazy arrays stay lazy, and no values are computed.

    Parameters
    ----------
    cubes_or_components : Cube or Coord or CellMeasure or AncillaryVariable or iterable
        A single object, or an iterable of objects of these types.
    as_type : dtype-like, optional
        The target string dtype, for example ``"U20"``, ``"T"`` or
        ``numpy.dtype(object)``. Must have kind ``O``, ``T`` or ``U``.
        Arrays are cast with :meth:`numpy.ndarray.astype` semantics, so a
        fixed-width target such as ``"U5"`` can truncate longer strings.
        Default is ``None``, which keeps each array's dtype.
    fill_masked : str, optional
        Value used in place of masked string elements. It is applied after
        the cast, so it must fit the resulting dtype. A fill that is too
        long for a fixed-width ``U`` dtype raises :exc:`ValueError`.
    in_place : bool, default False
        If ``False``, return new objects. Only modified cubes and components
        are copied. Unchanged ones are returned as the same objects, and a
        modified cube shares its unchanged components with the input. If
        ``True``, modify the supplied objects and return them. Components
        shared between cubes are changed for all of those cubes.

    Returns
    -------
    Cube or Coord or CellMeasure or AncillaryVariable or list
        A single object if a single object was given. For an iterable, the
        same container type is returned for :class:`~iris.cube.CubeList`,
        :class:`list` and :class:`tuple`. Other iterables, including
        generators, are returned as a :class:`list`.

    Notes
    -----
    Fixed-width ``U`` arrays drop trailing NUL characters when read back, so
    a fill value of ``"\\0"`` reads as an empty string in that dtype. Use
    ``T`` or ``O`` to keep it.

    Examples
    --------
    ::

        cubes = convert_strings(cubes, "T")
        convert_strings(cubes, "U20", in_place=True)
        convert_strings(cubes, fill_masked="\\0", in_place=True)
        coord = convert_strings(cube.coord("expt"), "U5", fill_masked="\\0")
    """
    from iris.coords import AncillaryVariable, CellMeasure, Coord
    from iris.cube import Cube

    dtype = _resolve_string_dtype(as_type)
    single_types = (Cube, Coord, CellMeasure, AncillaryVariable)

    def convert_one(item: Any) -> Any:
        if isinstance(item, Cube):
            return _convert_cube(item, dtype, fill_masked, in_place)
        if isinstance(item, single_types):
            return _convert_component(item, dtype, fill_masked, in_place)
        msg = (
            "Expected a Cube, Coord, CellMeasure or AncillaryVariable, "
            f"got {type(item).__name__!r}."
        )
        raise TypeError(msg)

    if isinstance(cubes_or_components, single_types):
        return convert_one(cubes_or_components)

    results = [convert_one(item) for item in cubes_or_components]
    if isinstance(cubes_or_components, tuple):
        return tuple(results)
    if isinstance(cubes_or_components, list):
        return type(cubes_or_components)(results)
    return results


@dataclass
class CMLSettings(threading.local):
    """Settings for controlling the behaviour and formatting of the CML output.

    Use the ``set`` method of this class as a context manager to temporarily
    modify the settings.
    """

    numpy_formatting: bool = True
    data_array_stats: bool = False
    coord_checksum: bool = False
    coord_data_array_stats: bool = False
    coord_order: bool = False
    array_edgeitems: int = 3
    masked_value_count: bool = False

    @contextmanager
    def set(
        self,
        numpy_formatting: bool | None = None,
        data_array_stats: bool | None = None,
        coord_checksum: bool | None = None,
        coord_data_array_stats: bool | None = None,
        coord_order: bool | None = None,
        array_edgeitems: int | None = None,
        masked_value_count: bool | None = None,
    ):
        """Context manager to control the CML output settings.

        Use this method in a `with` statement to override specific output settings
        of the Cube Metadata Language (CML), e.g. as generated from ``cube.xml()``.

        Example:

        # Generate a CML output for a cube, but also include array statistics for the
        # cube coordinate data:

        .. code-block:: python

            with iris.CML_SETTINGS.set(coord_data_array_stats=True):
                print(cube.xml())


        Parameters
        ----------
        numpy_formatting : bool or None, optional
            Whether to use numpy-style formatting for arrays.
        data_array_stats : bool or None, optional
            Whether to include statistics for cube data array.
        coord_checksum : bool or None, optional
            Whether to include a checksum for coordinate data arrays.
        coord_data_array_stats : bool or None, optional
            Whether to include statistics for coordinate data arrays.
        coord_order : bool or None, optional
            Whether to output the array ordering (i.e. Fortran/C) for coordinate data arrays.
        array_edgeitems : int or None, optional
            The number of elements to display at the edges of arrays.
        masked_value_count : bool or None, optional
            Whether to include a count of masked values in the output.
        """
        # Keep track of current state:
        prev_state = self.__dict__.copy()

        # Set new values for non-None arguments:
        opts = {k: v for k, v in list(locals().items()) if v is not None}
        self.__dict__.update(opts)

        # Try/finally block needed to ensure previous state is reinstated
        # if code yielded to raises an exception.
        try:
            yield

        finally:
            # Reinstate previous values
            self.__dict__.update(prev_state)


# Global CML settings object for use as context manager
CML_SETTINGS: CMLSettings = CMLSettings()
