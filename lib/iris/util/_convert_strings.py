# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Implementation of :func:`iris.util.convert_strings`."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import numpy.ma as ma

from iris._data_manager import DataManager
from iris._lazy_data import is_lazy_data, is_masked_data

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import ArrayLike, DTypeLike

    from iris.coords import AncillaryVariable, CellMeasure, Coord
    from iris.cube import Cube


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


def _component_arrays(component: Any) -> dict[str, ArrayLike]:
    """Return the value arrays of a component, keyed by attribute name.

    A coord has ``points`` and, if present, ``bounds``. Other components
    have only ``data``.
    """
    from iris.coords import Coord

    if isinstance(component, Coord):
        arrays = {"points": component.core_points()}
        if component.has_bounds():
            arrays["bounds"] = component.core_bounds()
        return arrays
    return {"data": component.core_data()}


def _set_component_array(component: Any, name: str, array: ArrayLike) -> None:
    setattr(component, name, array)


# Maps each component array name to the DataManager attribute holding it.
_DATA_MANAGER_ATTRS = {
    "points": "_values_dm",
    "data": "_values_dm",
    "bounds": "_bounds_dm",
}


def _convert_component(
    component: Any,
    dtype: np.dtype | None,
    fill_masked: str | None,
    in_place: bool,
) -> Any:
    """Convert a coord, cell measure or ancillary variable.

    Both the points and the bounds of a coord are converted. Returns the same
    object if nothing changes. Otherwise, returns the component itself when
    ``in_place`` is set, or else a copy that shares unchanged metadata and
    mesh state with the original.
    """
    old = _component_arrays(component)
    new = {
        name: _convert_string_array(array, dtype, fill_masked)
        for name, array in old.items()
    }
    changed = {name: array for name, array in new.items() if array is not old[name]}
    if not changed:
        return component

    if in_place:
        for name, array in changed.items():
            _set_component_array(component, name, array)
        return component

    # Replacing each converted array in the memo stops deepcopy from copying
    # the old arrays. Unchanged arrays and other attributes are still copied.
    memo = {
        id(getattr(component, _DATA_MANAGER_ATTRS[name])): DataManager(array)
        for name, array in changed.items()
    }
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

    Processes the data of each :class:`~iris.cube.Cube`, the points and bounds
    of each :class:`~iris.coords.Coord`, and the data of each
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
