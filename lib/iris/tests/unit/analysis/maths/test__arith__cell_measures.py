# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for cell measures and ancillary variables in cube arithmetic."""

import operator

import dask.array as da
import numpy as np
import pytest

import iris.analysis.maths
from iris.coords import AncillaryVariable, CellMeasure, DimCoord
from iris.cube import Cube


def _cube_with_cell_measure_and_ancillary_variable():
    x_coord = DimCoord(np.arange(3.0), long_name="x", units="1")
    cell_area = CellMeasure(
        np.array([1.0, 2.0, 3.0]), measure="area", var_name="cell_area", units="m2"
    )
    land_flag = AncillaryVariable(np.array([0, 1, 0]), long_name="land_flag")
    return Cube(
        np.array([1.0, 2.0, 4.0]),
        long_name="air_temperature",
        units="K",
        dim_coords_and_dims=[(x_coord, 0)],
        cell_measures_and_dims=[(cell_area, 0)],
        ancillary_variables_and_dims=[(land_flag, 0)],
    )


def _assert_kept(result, cube):
    assert result.cell_measures() == cube.cell_measures()
    assert result.cell_measure_dims("cell_area") == (0,)
    assert result.ancillary_variables() == cube.ancillary_variables()
    assert result.ancillary_variable_dims("land_flag") == (0,)


@pytest.mark.parametrize(
    "operation",
    [operator.add, operator.sub, operator.mul, operator.truediv],
    ids=["add", "sub", "mul", "truediv"],
)
@pytest.mark.parametrize(
    "other",
    [2.0, np.array([1.0, 2.0, 3.0]), da.from_array([1.0, 2.0, 3.0])],
    ids=["number", "numpy", "dask"],
)
def test_cube_and_non_cube_keeps(operation, other):
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = operation(cube, other)
    _assert_kept(result, cube)
    assert result.cell_measure("cell_area") is not cube.cell_measure("cell_area")


def test_power_keeps():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = cube**2
    _assert_kept(result, cube)


def test_non_cube_first_keeps():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = 2.0 * cube
    _assert_kept(result, cube)


def test_cube_and_coord_keeps():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = iris.analysis.maths.divide(cube, cube.coord("x") + 1.0)
    _assert_kept(result, cube)


def test_in_place_keeps():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    expected = _cube_with_cell_measure_and_ancillary_variable()
    cube *= 3.0
    _assert_kept(cube, expected)


@pytest.mark.parametrize(
    "operation",
    [
        iris.analysis.maths.abs,
        iris.analysis.maths.exp,
        iris.analysis.maths.log,
        iris.analysis.maths.log2,
        iris.analysis.maths.log10,
        lambda cube: iris.analysis.maths.apply_ufunc(np.sqrt, cube),
    ],
    ids=["abs", "exp", "log", "log2", "log10", "apply_ufunc"],
)
def test_single_cube_operation_keeps(operation):
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = operation(cube)
    _assert_kept(result, cube)


def test_lazy_cell_measure_stays_lazy():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    cube.cell_measure("cell_area").data = da.from_array([1.0, 2.0, 3.0])
    result = cube * 2.0
    assert result.cell_measure("cell_area").has_lazy_data()


def test_metadata_still_cleared():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    cube.attributes["STASH"] = "m01s00i024"
    result = cube + 1.0
    assert result.name() == "unknown"
    assert "STASH" not in result.attributes


def test_cube_and_cube_drops():
    """Cube with cube: Resolve has no support for these yet.

    See https://github.com/SciTools/iris/issues/3839.
    """
    cube = _cube_with_cell_measure_and_ancillary_variable()
    result = cube + cube.copy()
    assert result.cell_measures() == []
    assert result.ancillary_variables() == []


def test_cube_and_cube_in_place_drops():
    cube = _cube_with_cell_measure_and_ancillary_variable()
    cube += cube.copy()
    assert cube.cell_measures() == []
    assert cube.ancillary_variables() == []
