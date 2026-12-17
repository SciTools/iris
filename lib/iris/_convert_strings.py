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


_STRING_DTYPE_KINDS = ("O", "S", "T", "U")


def _resolve_string_dtype(as_type: DTypeLike | None) -> np.dtype | None:
    result = None
    if as_type is not None:
        result = np.dtype(as_type)
        if result.kind not in _STRING_DTYPE_KINDS:
            msg = (
                "Expected a string dtype (kind 'O', 'T', 'S' or 'U') for 'as_type', "
                f"got {result!r}."
            )
            raise ValueError(msg)
    return result


def _longest_length(values: np.ndarray) -> int:
    """Return the length of the longest element of a string array, or 0."""
    result = 0
    values = values.ravel()
    if values.size:
        if values.dtype.kind == "O":
            result = int(np.frompyfunc(len, 1, 1)(values).max())
        else:
            result = int(np.char.str_len(values).max())
    return result


def _dask_longest_length(array: da.Array) -> int:
    """Scan every chunk of a lazy string array for its longest element.

    Only the scalar result is kept. The array itself is not changed.
    """

    def block_longest(block: ArrayLike) -> np.ndarray:
        length = _longest_length(np.asarray(ma.getdata(block)))
        result = np.full((1,) * np.ndim(block), length, dtype=np.int64)
        return result

    counts = array.map_blocks(
        block_longest,
        chunks=tuple((1,) * n for n in array.numblocks),
        dtype=np.int64,
    )
    result = int(counts.max().compute())
    return result


def _resolve_array_dtype(
    array: ArrayLike, dtype: np.dtype | None, fill_masked: str | None
) -> np.dtype | None:
    """Return the dtype to cast one array to, or ``None`` to keep its dtype.

    An unsized ``U`` target is resolved for each array separately. An array
    that is already fixed-width ``U`` keeps its dtype. Otherwise the width is
    the longest element, or the length of *fill_masked* if that is longer,
    with a minimum of 1.
    """
    result = dtype
    if dtype is not None and dtype.kind == "U" and not dtype.itemsize:
        if array.dtype.kind == "U" and array.dtype.itemsize:
            result = None
        else:
            if is_lazy_data(array):
                longest = _dask_longest_length(array)
            else:
                longest = _longest_length(np.asarray(ma.getdata(array)))
            if fill_masked is not None:
                longest = max(longest, len(fill_masked))
            result = np.dtype(f"U{max(longest, 1)}")
    return result


def _convert_string_array(
    array: ArrayLike, dtype: np.dtype | None, fill_masked: str | None
) -> ArrayLike:
    """Cast and fill a single array, returning the same object if unchanged."""
    result = array
    if array.dtype.kind in _STRING_DTYPE_KINDS:
        target = dtype
        if target is None and array.dtype.kind == "S":
            # Bytes arrays are converted to the Unicode type, as Iris saves them.
            target = np.dtype("U")
        target = _resolve_array_dtype(array, target, fill_masked)
        if target is not None and result.dtype != target:
            result = result.astype(target)

        if fill_masked is not None:
            # Lazy fixed-width dtypes may report a width of zero, which is skipped.
            itemsize = result.dtype.itemsize
            if (
                result.dtype.kind == "U"
                and itemsize
                and len(fill_masked) > itemsize // 4
            ):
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
        result = {"points": component.core_points()}
        if component.has_bounds():
            result["bounds"] = component.core_bounds()
    else:
        result = {"data": component.core_data()}
    return result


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
    result = component
    if changed and in_place:
        for name, array in changed.items():
            setattr(component, name, array)
    elif changed:
        # Replacing each converted array in the memo stops deepcopy from copying
        # the old arrays. Unchanged arrays and other attributes are still copied.
        memo = {
            id(getattr(component, _DATA_MANAGER_ATTRS[name])): DataManager(array)
            for name, array in changed.items()
        }
        result = deepcopy(component, memo)
    return result


def _convert_cube(
    cube: Cube, dtype: np.dtype | None, fill_masked: str | None, in_place: bool
) -> Cube:
    """Convert a cube's data and components, returning the same object if unchanged."""
    from iris.cube import Cube

    old_data = cube.core_data()
    dataless = cube.is_dataless()
    new_data = None if dataless else _convert_string_array(old_data, dtype, fill_masked)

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
        result = cube
    else:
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
            result = cube
        else:
            new_cube = Cube(
                new_data,
                shape=cube.shape if dataless else None,
                dim_coords_and_dims=[(new, dims) for _, new, dims in dim_results],
                aux_coords_and_dims=[(new, dims) for _, new, dims in aux_results],
                cell_measures_and_dims=[
                    (new, dims) for _, new, dims in measure_results
                ],
                ancillary_variables_and_dims=[
                    (new, dims) for _, new, dims in ancillary_results
                ],
            )
            new_cube.metadata = deepcopy(cube.metadata)

            # Derived coordinates must refer to the coordinate objects of the new
            # cube.
            coord_mapping = {id(old): new for old, new, _ in dim_results + aux_results}
            for factory in cube.aux_factories:
                new_cube.add_aux_factory(factory.updated(coord_mapping))
            result = new_cube
    return result


def convert_strings(
    cubes_or_components: Any,
    as_type: DTypeLike | None = None,
    *,
    fill_masked: str | None = None,
    in_place: bool = False,
) -> Any:
    """Implement :func:`iris.util.convert_strings`."""
    from iris.coords import AncillaryVariable, CellMeasure, Coord
    from iris.cube import Cube

    dtype = _resolve_string_dtype(as_type)
    component_types = (Coord, CellMeasure, AncillaryVariable)
    array_types = (np.ndarray, da.Array)

    def convert_one(item: Any) -> Any:
        if isinstance(item, Cube):
            result = _convert_cube(item, dtype, fill_masked, in_place)
        elif isinstance(item, component_types):
            result = _convert_component(item, dtype, fill_masked, in_place)
        elif isinstance(item, array_types):
            result = _convert_string_array(item, dtype, fill_masked)
        else:
            msg = (
                "Expected a Cube, Coord, CellMeasure, AncillaryVariable or array, "
                f"got {type(item).__name__!r}."
            )
            raise TypeError(msg)
        return result

    single = isinstance(cubes_or_components, (Cube, *component_types, *array_types))
    items = [cubes_or_components] if single else list(cubes_or_components)
    # Checked before any conversion, so that no input is changed on error.
    if in_place and any(isinstance(item, array_types) for item in items):
        msg = (
            "in_place=True cannot be used with bare arrays, because their dtype "
            "cannot be changed in place. Use the returned arrays instead."
        )
        raise ValueError(msg)

    results = [convert_one(item) for item in items]
    if single:
        result = results[0]
    elif isinstance(cubes_or_components, tuple):
        result = tuple(results)
    elif isinstance(cubes_or_components, list):
        result = type(cubes_or_components)(results)
    else:
        result = results
    return result
