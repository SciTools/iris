# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for the `iris.cube.Cube` class."""

from collections import namedtuple
from itertools import permutations
from unittest import mock

from cf_units import Unit
import dask.array as da
from distributed import Client
import numpy as np
import numpy.ma as ma
import pytest

from iris._lazy_data import as_lazy_data
import iris.analysis
from iris.analysis import MEAN, SUM, Aggregator, WeightedAggregator
import iris.aux_factory
from iris.aux_factory import HybridHeightFactory
from iris.common.metadata import BaseMetadata
import iris.coords
from iris.coords import AncillaryVariable, AuxCoord, CellMeasure, CellMethod, DimCoord
from iris.cube import Cube, CubeAttrsDict
import iris.exceptions
from iris.exceptions import (
    AncillaryVariableNotFoundError,
    CannotAddError,
    CellMeasureNotFoundError,
    CoordinateNotFoundError,
    CubeComponentNotFoundError,
    UnitConversionError,
)
from iris.tests import _shared_utils
import iris.tests.stock as stock
from iris.tests.stock.mesh import sample_mesh, sample_mesh_cube, sample_meshcoord
from iris.warnings import IrisUserWarning, IrisVagueMetadataWarning


@pytest.fixture(params=[True, False], ids=["dataless", "with_data"])
def dataless(request):
    return request.param


class Test___init___data:
    def test_ndarray(self):
        # np.ndarray should be allowed through
        data = np.arange(12).reshape(3, 4)
        cube = Cube(data)
        assert type(cube.data) is np.ndarray
        _shared_utils.assert_array_equal(cube.data, data)

    def test_masked(self):
        # ma.MaskedArray should be allowed through
        data = ma.masked_greater(np.arange(12).reshape(3, 4), 1)
        cube = Cube(data)
        assert type(cube.data) is ma.MaskedArray
        _shared_utils.assert_masked_array_equal(cube.data, data)

    def test_masked_no_mask(self):
        # ma.MaskedArray should be allowed through even if it has no mask
        data = ma.masked_array(np.arange(12).reshape(3, 4), False)
        cube = Cube(data)
        assert type(cube.data) is ma.MaskedArray
        _shared_utils.assert_masked_array_equal(cube.data, data)

    def test_matrix(self):
        # Subclasses of np.ndarray should be coerced back to np.ndarray.
        # (Except for np.ma.MaskedArray.)
        data = np.matrix([[1, 2, 3], [4, 5, 6]])
        cube = Cube(data)
        assert type(cube.data) is np.ndarray
        _shared_utils.assert_array_equal(cube.data, data)


class Test_data_dtype_fillvalue:
    def _sample_data(self, dtype=("f4"), masked=False, fill_value=None, lazy=False):
        data = np.arange(6).reshape((2, 3))
        dtype = np.dtype(dtype)
        data = data.astype(dtype)
        if masked:
            data = ma.masked_array(
                data, mask=[[0, 1, 0], [0, 0, 0]], fill_value=fill_value
            )
        if lazy:
            data = as_lazy_data(data)
        return data

    def _sample_cube(self, dtype=("f4"), masked=False, fill_value=None, lazy=False):
        data = self._sample_data(
            dtype=dtype, masked=masked, fill_value=fill_value, lazy=lazy
        )
        cube = Cube(data)
        return cube

    def test_realdata_change(self):
        # Check re-assigning real data.
        cube = self._sample_cube()
        assert cube.dtype == np.float32
        new_dtype = np.dtype("i4")
        new_data = self._sample_data(dtype=new_dtype)
        cube.data = new_data
        assert cube.core_data() is new_data
        assert cube.dtype == new_dtype

    def test_realmaskdata_change(self):
        # Check re-assigning real masked data.
        cube = self._sample_cube(masked=True, fill_value=1234)
        assert cube.dtype == np.float32
        new_dtype = np.dtype("i4")
        new_fill_value = 4321
        new_data = self._sample_data(
            masked=True, fill_value=new_fill_value, dtype=new_dtype
        )
        cube.data = new_data
        assert cube.core_data() is new_data
        assert cube.dtype == new_dtype
        assert cube.data.fill_value == new_fill_value

    def test_lazydata_change(self):
        # Check re-assigning lazy data.
        cube = self._sample_cube(lazy=True)
        assert cube.core_data().dtype == np.float32
        new_dtype = np.dtype("f8")
        new_data = self._sample_data(new_dtype, lazy=True)
        cube.data = new_data
        assert cube.core_data() is new_data
        assert cube.dtype == new_dtype

    def test_lazymaskdata_change(self):
        # Check re-assigning lazy masked data.
        cube = self._sample_cube(masked=True, fill_value=1234, lazy=True)
        assert cube.core_data().dtype == np.float32
        new_dtype = np.dtype("f8")
        new_fill_value = 4321
        new_data = self._sample_data(
            dtype=new_dtype, masked=True, fill_value=new_fill_value, lazy=True
        )
        cube.data = new_data
        assert cube.core_data() is new_data
        assert cube.dtype == new_dtype
        assert cube.data.fill_value == new_fill_value

    def test_lazydata_realise(self):
        # Check touching lazy data.
        cube = self._sample_cube(lazy=True)
        data = cube.data
        assert cube.core_data() is data
        assert cube.dtype == np.float32

    def test_lazymaskdata_realise(self):
        # Check touching masked lazy data.
        fill_value = 27.3
        cube = self._sample_cube(masked=True, fill_value=fill_value, lazy=True)
        data = cube.data
        assert cube.core_data() is data
        assert cube.dtype == np.float32
        assert data.fill_value == np.float32(fill_value)

    def test_realmaskedconstantint_realise(self):
        masked_data = ma.masked_array([666], mask=True)
        masked_constant = masked_data[0]
        cube = Cube(masked_constant)
        data = cube.data
        assert ma.isMaskedArray(data)
        assert not isinstance(data, ma.core.MaskedConstant)

    def test_lazymaskedconstantint_realise(self):
        dtype = np.dtype("i2")
        masked_data = ma.masked_array([666], mask=True, dtype=dtype)
        masked_constant = masked_data[0]
        masked_constant_lazy = as_lazy_data(masked_constant)
        cube = Cube(masked_constant_lazy)
        data = cube.data
        assert ma.isMaskedArray(data)
        assert not isinstance(data, ma.core.MaskedConstant)

    def test_lazydata___getitem__dtype(self):
        fill_value = 1234
        dtype = np.dtype("int16")
        masked_array = ma.masked_array(
            np.arange(5),
            mask=[0, 0, 1, 0, 0],
            fill_value=fill_value,
            dtype=dtype,
        )
        lazy_masked_array = as_lazy_data(masked_array)
        cube = Cube(lazy_masked_array)
        subcube = cube[3:]
        assert subcube.dtype == dtype
        assert subcube.data.fill_value == fill_value


class Test_extract:
    def _create_cube(self, dataless, data, shape, long_name="a1"):
        # moderates behaviour when testing dataless or with-data cubes
        if dataless:
            cube = Cube(data=None, long_name=long_name, shape=shape)
        else:
            cube = Cube(data=data, long_name=long_name, shape=None)
        return cube

    def test_scalar_cube_exists(self, dataless):
        # Ensure that extract is able to extract a scalar cube.
        constraint = iris.Constraint(name="a1")
        cube = self._create_cube(dataless, data=1, shape=())
        res = cube.extract(constraint)
        assert res is cube

    def test_scalar_cube_noexists(self, dataless):
        # Ensure that extract does not return a non-matching scalar cube.
        constraint = iris.Constraint(name="a2")
        cube = self._create_cube(dataless, data=1, shape=())
        res = cube.extract(constraint)
        assert res is None

    def test_scalar_cube_coord_match(self, dataless):
        # Ensure that extract is able to extract a scalar cube according to
        # constrained scalar coordinate.
        constraint = iris.Constraint(scalar_coord=0)
        cube = self._create_cube(dataless, data=1, shape=())
        coord = iris.coords.AuxCoord(0, long_name="scalar_coord")
        cube.add_aux_coord(coord, None)
        res = cube.extract(constraint)
        assert res is cube

    def test_scalar_cube_coord_nomatch(self, dataless):
        # Ensure that extract is not extracting a scalar cube with scalar
        # coordinate that does not match the constraint.
        constraint = iris.Constraint(scalar_coord=1)
        cube = self._create_cube(dataless, data=1, shape=())
        coord = iris.coords.AuxCoord(0, long_name="scalar_coord")
        cube.add_aux_coord(coord, None)
        res = cube.extract(constraint)
        assert res is None

    def test_1d_cube_exists(self, dataless):
        # Ensure that extract is able to extract from a 1d cube.
        constraint = iris.Constraint(name="a1")
        cube = self._create_cube(dataless, data=[1], shape=(1,))
        res = cube.extract(constraint)
        assert res is cube

    def test_1d_cube_noexists(self, dataless):
        # Ensure that extract does not return a non-matching 1d cube.
        constraint = iris.Constraint(name="a2")
        cube = self._create_cube(dataless, data=[1], shape=(1,))
        res = cube.extract(constraint)
        assert res is None


class Test_xml:
    def test_checksum_ignores_masked_values(self, request):
        # Mask out an single element.
        data = ma.arange(12).reshape(3, 4)
        data[1, 2] = ma.masked
        cube = Cube(data)
        _shared_utils.assert_CML(request, cube)

        # If we change the underlying value before masking it, the
        # checksum should be unaffected.
        data = ma.arange(12).reshape(3, 4)
        data[1, 2] = 42
        data[1, 2] = ma.masked
        cube = Cube(data)
        _shared_utils.assert_CML(request, cube)

    def test_byteorder_default(self):
        cube = Cube(np.arange(3))
        assert "byteorder" in cube.xml()

    def test_byteorder_false(self):
        cube = Cube(np.arange(3))
        assert "byteorder" not in cube.xml(byteorder=False)

    def test_byteorder_true(self):
        cube = Cube(np.arange(3))
        assert "byteorder" in cube.xml(byteorder=True)

    def test_cell_measures(self, request):
        cube = stock.simple_3d_w_multidim_coords()
        cm_a = iris.coords.CellMeasure(
            np.zeros(cube.shape[-2:]), measure="area", units="1"
        )
        cube.add_cell_measure(cm_a, (1, 2))
        cm_v = iris.coords.CellMeasure(
            np.zeros(cube.shape),
            measure="volume",
            long_name="madeup",
            units="m3",
        )
        cube.add_cell_measure(cm_v, (0, 1, 2))
        _shared_utils.assert_CML(request, cube)

    def test_ancils(self, request):
        cube = stock.simple_2d_w_multidim_coords()
        av = iris.coords.AncillaryVariable(
            np.zeros(cube.shape), long_name="xy", var_name="vxy", units="1"
        )
        cube.add_ancillary_variable(av, (0, 1))
        _shared_utils.assert_CML(request, cube)

    def test_array_stats(self, request):
        cube = stock.simple_2d_w_multidim_coords()
        with iris.util.CML_SETTINGS.set(
            data_array_stats=True,
            coord_data_array_stats=True,
            coord_checksum=True,
            masked_value_count=True,
        ):
            _shared_utils.assert_CML(request, cube)

    def test_alt_array_formatting(self, request):
        cube = stock.simple_2d_w_multidim_coords()
        aux = iris.coords.AuxCoord(
            np.array([f"val_{i}" for i in range(cube.shape[0])]), long_name="baz"
        )
        cube.add_aux_coord(aux, 0)
        with iris.util.CML_SETTINGS.set(numpy_formatting=False, array_edgeitems=4):
            _shared_utils.assert_CML(request, cube)


class Test_collapsed__lazy:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.data = np.arange(6.0).reshape((2, 3))
        self.lazydata = as_lazy_data(self.data)
        cube = Cube(self.lazydata)
        for i_dim, name in enumerate(("y", "x")):
            npts = cube.shape[i_dim]
            coord = DimCoord(np.arange(npts), long_name=name)
            cube.add_dim_coord(coord, i_dim)
        self.cube = cube

    def test_dim0_lazy(self):
        cube_collapsed = self.cube.collapsed("y", MEAN)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, [1.5, 2.5, 3.5])
        assert not cube_collapsed.has_lazy_data()

    def test_dim0_lazy_weights_none(self):
        cube_collapsed = self.cube.collapsed("y", MEAN, weights=None)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, [1.5, 2.5, 3.5])
        assert not cube_collapsed.has_lazy_data()

    def test_dim1_lazy(self):
        cube_collapsed = self.cube.collapsed("x", MEAN)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, [1.0, 4.0])
        assert not cube_collapsed.has_lazy_data()

    def test_dim1_lazy_weights_none(self):
        cube_collapsed = self.cube.collapsed("x", MEAN, weights=None)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, [1.0, 4.0])
        assert not cube_collapsed.has_lazy_data()

    def test_multidims(self):
        # Check that MEAN works with multiple dims.
        cube_collapsed = self.cube.collapsed(("x", "y"), MEAN)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_all_close(cube_collapsed.data, 2.5)

    def test_multidims_weights_none(self):
        # Check that MEAN works with multiple dims.
        cube_collapsed = self.cube.collapsed(("x", "y"), MEAN, weights=None)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_all_close(cube_collapsed.data, 2.5)

    def test_non_lazy_aggregator(self):
        # An aggregator which doesn't have a lazy function should still work.
        dummy_agg = Aggregator("custom_op", lambda x, axis=None: np.mean(x, axis=axis))
        result = self.cube.collapsed("x", dummy_agg)
        assert not result.has_lazy_data()
        _shared_utils.assert_array_equal(result.data, np.mean(self.data, axis=1))


class Test_collapsed__multidim_weighted_with_arr:
    @pytest.fixture(autouse=True)
    def _multidim_arr_setup(self):
        self.data = np.arange(6.0).reshape((2, 3))
        self.lazydata = as_lazy_data(self.data)
        # Test cubes with (same-valued) real and lazy data
        cube_real = Cube(self.data, units="kg m-2 s-1")
        for i_dim, name in enumerate(("y", "x")):
            npts = cube_real.shape[i_dim]
            coord = DimCoord(np.arange(npts), long_name=name)
            cube_real.add_dim_coord(coord, i_dim)
        self.cube_real = cube_real
        self.cube_lazy = cube_real.copy(data=self.lazydata)
        # Test weights and expected result for a y-collapse
        self.y_weights = np.array([0.3, 0.5])
        self.full_weights_y = np.broadcast_to(
            self.y_weights.reshape((2, 1)), cube_real.shape
        )
        self.expected_result_y = np.array([1.875, 2.875, 3.875])
        # Test weights and expected result for an x-collapse
        self.x_weights = np.array([0.7, 0.4, 0.6])
        self.full_weights_x = np.broadcast_to(
            self.x_weights.reshape((1, 3)), cube_real.shape
        )
        self.expected_result_x = np.array([0.941176, 3.941176])

    def test_weighted_fullweights_real_y(self):
        # Supplying full-shape weights for collapsing over a single dimension.
        cube_collapsed = self.cube_real.collapsed(
            "y", MEAN, weights=self.full_weights_y
        )
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_y
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_fullweights_lazy_y(self):
        # Full-shape weights, lazy data :  Check lazy result, same values as real calc.
        cube_collapsed = self.cube_lazy.collapsed(
            "y", MEAN, weights=self.full_weights_y
        )
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_y
        )
        assert cube_collapsed.units == "kg m-2 s-1"

    def test_weighted_1dweights_real_y(self):
        # 1-D weights, real data :  Check same results as full-shape.
        cube_collapsed = self.cube_real.collapsed("y", MEAN, weights=self.y_weights)
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_y
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_1dweights_lazy_y(self):
        # 1-D weights, lazy data :  Check lazy result, same values as real calc.
        cube_collapsed = self.cube_lazy.collapsed("y", MEAN, weights=self.y_weights)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_y
        )
        assert cube_collapsed.units == "kg m-2 s-1"

    def test_weighted_fullweights_real_x(self):
        # Full weights, real data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube_real.collapsed(
            "x", MEAN, weights=self.full_weights_x
        )
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_x
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_fullweights_lazy_x(self):
        # Full weights, lazy data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube_lazy.collapsed(
            "x", MEAN, weights=self.full_weights_x
        )
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_x
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_1dweights_real_x(self):
        # 1-D weights, real data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube_real.collapsed("x", MEAN, weights=self.x_weights)
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_x
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_1dweights_lazy_x(self):
        # 1-D weights, lazy data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube_lazy.collapsed("x", MEAN, weights=self.x_weights)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(
            cube_collapsed.data, self.expected_result_x
        )
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_fullweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube_real.collapsed("y", SUM, weights=self.full_weights_y)
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_fullweights_adapt_units_lazy_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube_lazy.collapsed("y", SUM, weights=self.full_weights_y)
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_1dweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube_real.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_1dweights_adapt_units_lazy_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube_lazy.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_1dweights_lazy_y(self):
        # 1-D weights, lazy data :  Check lazy result, same values as real calc.
        expected = self.cube_real.collapsed("y", SUM, weights=self.y_weights)
        cube_collapsed = self.cube_lazy.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, expected.data)

    def test_weighted_sum_1dweights_lazy_x(self):
        # 1-D weights, lazy data, ** collapse X ** :  as for 'y' case above
        expected = self.cube_real.collapsed("x", SUM, weights=self.x_weights)
        cube_collapsed = self.cube_lazy.collapsed("x", SUM, weights=self.x_weights)
        assert cube_collapsed.has_lazy_data()
        _shared_utils.assert_array_almost_equal(cube_collapsed.data, expected.data)

    def test_weighted_sum_with_unknown_units_real_y(self):
        # Check that units are adapted correctly ('unknown' * '1' = 'unknown')
        # Note: does not need to be adapted in subclasses since 'unknown'
        # multiplied by any unit is 'unknown'
        self.cube_real.units = "unknown"
        cube_collapsed = self.cube_real.collapsed(
            "y",
            SUM,
            weights=self.full_weights_y,
        )
        assert cube_collapsed.units == "unknown"

    def test_weighted_sum_with_unknown_units_lazy_y(self):
        # Check that units are adapted correctly ('unknown' * '1' = 'unknown')
        # Note: does not need to be adapted in subclasses since 'unknown'
        # multiplied by any unit is 'unknown'
        self.cube_lazy.units = "unknown"
        cube_collapsed = self.cube_lazy.collapsed(
            "y",
            SUM,
            weights=self.full_weights_y,
        )
        assert cube_collapsed.units == "unknown"


class Test_collapsed__multidim_weighted_with_arr_dataless:
    @pytest.fixture(autouse=True)
    def _multidim_arr_dataless_setup(self):
        self.shape = (2, 3)

        # Test cubes with (same-valued) real and lazy data
        cube = Cube(None, units="kg m-2 s-1", shape=self.shape)
        for i_dim, name in enumerate(("y", "x")):
            npts = cube.shape[i_dim]
            coord = DimCoord(np.arange(npts), long_name=name)
            cube.add_dim_coord(coord, i_dim)
        self.cube = cube
        # Test weights and expected result for a y-collapse
        self.y_weights = np.array([0.3, 0.5])
        self.full_weights_y = np.broadcast_to(
            self.y_weights.reshape((2, 1)), cube.shape
        )
        self.expected_result_y = (3,)
        # Test weights and expected result for an x-collapse
        self.x_weights = np.array([0.7, 0.4, 0.6])
        self.full_weights_x = np.broadcast_to(
            self.x_weights.reshape((1, 3)), cube.shape
        )
        self.expected_result_x = (2,)

    def test_weighted_fullweights_real_y(self):
        # Supplying full-shape weights for collapsing over a single dimension.
        cube_collapsed = self.cube.collapsed("y", MEAN, weights=self.full_weights_y)
        assert cube_collapsed.shape == self.expected_result_y
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_1dweights_real_y(self):
        # 1-D weights, real data :  Check same results as full-shape.
        cube_collapsed = self.cube.collapsed("y", MEAN, weights=self.y_weights)
        assert cube_collapsed.shape == self.expected_result_y
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_fullweights_real_x(self):
        # Full weights, real data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube.collapsed("x", MEAN, weights=self.full_weights_x)
        assert cube_collapsed.shape == self.expected_result_x
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_1dweights_real_x(self):
        # 1-D weights, real data, ** collapse X ** :  as for 'y' case above
        cube_collapsed = self.cube.collapsed("x", MEAN, weights=self.x_weights)
        assert cube_collapsed.shape == self.expected_result_x
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_fullweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube.collapsed("y", SUM, weights=self.full_weights_y)
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_1dweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * 1 = kg m-2 s-1)
        cube_collapsed = self.cube.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg m-2 s-1"
        assert cube_collapsed.units.origin == "kg m-2 s-1"

    def test_weighted_sum_with_unknown_units_real_y(self):
        # Check that units are adapted correctly ('unknown' * '1' = 'unknown')
        # Note: does not need to be adapted in subclasses since 'unknown'
        # multiplied by any unit is 'unknown'
        self.cube.units = "unknown"
        cube_collapsed = self.cube.collapsed(
            "y",
            SUM,
            weights=self.full_weights_y,
        )
        assert cube_collapsed.data is None
        assert not cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "unknown"


# Simply redo the tests of Test_collapsed__multidim_weighted_with_arr (and dataless) with
# other allowed objects for weights


class Test_collapsed__multidim_weighted_with_cube(
    Test_collapsed__multidim_weighted_with_arr,
    Test_collapsed__multidim_weighted_with_arr_dataless,
):
    @pytest.fixture(autouse=True)
    def _multidim_cube_setup(self, _multidim_arr_setup):
        self.y_weights_original = self.y_weights
        self.full_weights_y_original = self.full_weights_y
        self.x_weights_original = self.x_weights
        self.full_weights_x_original = self.full_weights_x

        self.y_weights = self.cube_real[:, 0].copy(self.y_weights_original)
        self.y_weights.units = "m2"
        self.full_weights_y = self.cube_real.copy(self.full_weights_y_original)
        self.full_weights_y.units = "m2"
        self.x_weights = self.cube_real[0, :].copy(self.x_weights_original)
        self.full_weights_x = self.cube_real.copy(self.full_weights_x_original)

    def test_weighted_sum_fullweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * m2 = kg s-1)
        cube_collapsed = self.cube_real.collapsed("y", SUM, weights=self.full_weights_y)
        assert cube_collapsed.units == "kg s-1"

    def test_weighted_sum_fullweights_adapt_units_lazy_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * m2 = kg s-1)
        cube_collapsed = self.cube_lazy.collapsed("y", SUM, weights=self.full_weights_y)
        assert cube_collapsed.units == "kg s-1"

    def test_weighted_sum_1dweights_adapt_units_real_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * m2 = kg s-1)
        cube_collapsed = self.cube_real.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.units == "kg s-1"

    def test_weighted_sum_1dweights_adapt_units_lazy_y(self):
        # Check that units are adapted correctly (kg m-2 s-1 * m2 = kg s-1)
        cube_collapsed = self.cube_lazy.collapsed("y", SUM, weights=self.y_weights)
        assert cube_collapsed.has_lazy_data()
        assert cube_collapsed.units == "kg s-1"


class Test_collapsed__multidim_weighted_with_str(
    Test_collapsed__multidim_weighted_with_cube
):
    @pytest.fixture(autouse=True)
    def _multidim_str_setup(self, _multidim_cube_setup):
        self.full_weights_y = "full_y"
        self.full_weights_x = "full_x"
        self.y_weights = "y"
        self.x_weights = "1d_x"

        self.dim_metadata_full_y = iris.coords.CellMeasure(
            self.full_weights_y_original,
            long_name=self.full_weights_y,
            units="m2",
        )
        self.dim_metadata_full_x = iris.coords.AuxCoord(
            self.full_weights_x_original,
            long_name=self.full_weights_x,
            units="m2",
        )
        self.dim_metadata_1d_y = iris.coords.DimCoord(
            self.y_weights_original, long_name=self.y_weights, units="m2"
        )
        self.dim_metadata_1d_x = iris.coords.AncillaryVariable(
            self.x_weights_original, long_name=self.x_weights, units="m2"
        )

        for cube in (self.cube_real, self.cube_lazy):
            cube.add_cell_measure(self.dim_metadata_full_y, (0, 1))
            cube.add_aux_coord(self.dim_metadata_full_x, (0, 1))
            cube.remove_coord("y")
            cube.add_dim_coord(self.dim_metadata_1d_y, 0)
            cube.add_ancillary_variable(self.dim_metadata_1d_x, 1)


class Test_collapsed__multidim_weighted_with_dim_metadata(
    Test_collapsed__multidim_weighted_with_str
):
    @pytest.fixture(autouse=True)
    def _setup(self, _multidim_str_setup):
        self.full_weights_y = self.dim_metadata_full_y
        self.full_weights_x = self.dim_metadata_full_x
        self.y_weights = self.dim_metadata_1d_y
        self.x_weights = self.dim_metadata_1d_x


class Test_collapsed__1d_weights_array:
    # Weights given as a 1-D array for the collapsed dimension should be applied
    # along that dimension, for real and lazy data and all weighted aggregators.
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.data = np.arange(9.0).reshape((3, 3))
        self.weights = np.array([1.0, 0.0, 0.0])
        cube = Cube(self.data)
        cube.add_dim_coord(DimCoord(np.arange(3), long_name="y"), 0)
        cube.add_dim_coord(DimCoord(np.arange(3), long_name="x"), 1)
        self.cube_real = cube
        self.cube_lazy = cube.copy(data=as_lazy_data(self.data))

    @pytest.mark.parametrize("lazy", [False, True], ids=["real", "lazy"])
    @pytest.mark.parametrize("dim", [0, 1])
    def test_sum_weights_along_collapsed_dim(self, lazy, dim):
        cube = self.cube_lazy if lazy else self.cube_real
        name = ("y", "x")[dim]
        expected = np.sum(self.data * np.expand_dims(self.weights, 1 - dim), axis=dim)
        result = cube.collapsed(name, SUM, weights=self.weights)
        assert result.has_lazy_data() == lazy
        _shared_utils.assert_array_almost_equal(result.data, expected)

    @pytest.mark.parametrize("lazy", [False, True], ids=["real", "lazy"])
    def test_sum_returned(self, lazy):
        cube = self.cube_lazy if lazy else self.cube_real
        result, weights_sum = cube.collapsed(
            "y", SUM, weights=self.weights, returned=True
        )
        _shared_utils.assert_array_almost_equal(result.data, self.data[0])
        _shared_utils.assert_array_almost_equal(np.asarray(weights_sum), [1, 1, 1])

    @pytest.mark.parametrize("lazy", [False, True], ids=["real", "lazy"])
    @pytest.mark.parametrize("aggregator", [MEAN, SUM])
    def test_list_weights(self, lazy, aggregator):
        cube = self.cube_lazy if lazy else self.cube_real
        expected = cube.collapsed("y", aggregator, weights=self.weights)
        result = cube.collapsed("y", aggregator, weights=self.weights.tolist())
        _shared_utils.assert_array_almost_equal(result.data, expected.data)

    def test_lazy_weights(self):
        result = self.cube_lazy.collapsed("y", SUM, weights=as_lazy_data(self.weights))
        assert result.has_lazy_data()
        _shared_utils.assert_array_almost_equal(result.data, self.data[0])

    def test_wpercentile(self):
        full_weights = np.broadcast_to(self.weights.reshape((3, 1)), self.data.shape)
        expected = self.cube_real.collapsed(
            "y", iris.analysis.WPERCENTILE, weights=full_weights, percent=50
        )
        result = self.cube_real.collapsed(
            "y", iris.analysis.WPERCENTILE, weights=self.weights, percent=50
        )
        _shared_utils.assert_array_almost_equal(result.data, expected.data)


class Test_collapsed__cellmeasure_ancils:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6.0).reshape((2, 3)))
        for i_dim, name in enumerate(("y", "x")):
            npts = cube.shape[i_dim]
            coord = DimCoord(np.arange(npts), long_name=name)
            cube.add_dim_coord(coord, i_dim)
        self.ancillary_variable = AncillaryVariable([0, 1], long_name="foo")
        cube.add_ancillary_variable(self.ancillary_variable, 0)
        self.cell_measure = CellMeasure([0, 1], long_name="bar")
        cube.add_cell_measure(self.cell_measure, 0)
        self.cube = cube

    def test_ancillary_variables_and_cell_measures_kept(self):
        cube_collapsed = self.cube.collapsed("x", MEAN)
        assert cube_collapsed.ancillary_variables() == [self.ancillary_variable]

        assert cube_collapsed.cell_measures() == [self.cell_measure]

    def test_ancillary_variables_and_cell_measures_removed(self):
        cube_collapsed = self.cube.collapsed("y", MEAN)
        assert cube_collapsed.ancillary_variables() == []
        assert cube_collapsed.cell_measures() == []


class Test_collapsed__warning:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = Cube([[1, 2], [1, 2]])
        lat = DimCoord([1, 2], standard_name="latitude")
        lon = DimCoord([1, 2], standard_name="longitude")
        grid_lat = AuxCoord([1, 2], standard_name="grid_latitude")
        grid_lon = AuxCoord([1, 2], standard_name="grid_longitude")
        wibble = AuxCoord([1, 2], long_name="wibble")

        self.cube.add_dim_coord(lat, 0)
        self.cube.add_dim_coord(lon, 1)
        self.cube.add_aux_coord(grid_lat, 0)
        self.cube.add_aux_coord(grid_lon, 1)
        self.cube.add_aux_coord(wibble, 1)

    def _aggregator(self, uses_weighting):
        # Returns a mock aggregator with a mocked method (uses_weighting)
        # which returns the given True/False condition.
        aggregator = mock.Mock(spec=WeightedAggregator, lazy_func=None)
        aggregator.cell_method = None
        aggregator.uses_weighting = mock.Mock(return_value=uses_weighting)

        return aggregator

    def _assert_warn_collapse_without_weight(self, coords, warn):
        # Ensure that warning is raised.
        msg = "Collapsing spatial coordinate {!r} without weighting"
        for coord in coords:
            assert (
                mock.call(msg.format(coord), category=IrisUserWarning)
                in warn.call_args_list
            )

    def _assert_nowarn_collapse_without_weight(self, coords, warn):
        # Ensure that warning is not raised.
        msg = "Collapsing spatial coordinate {!r} without weighting"
        for coord in coords:
            assert not mock.call(msg.format(coord)) in warn.call_args_list

    def test_lat_lon_noweighted_aggregator(self, mocker):
        # Collapse latitude coordinate with unweighted aggregator.
        aggregator = mock.Mock(spec=Aggregator, lazy_func=None)
        aggregator.cell_method = None
        coords = ["latitude", "longitude"]

        warn = mocker.patch("warnings.warn")
        self.cube.collapsed(coords, aggregator, somekeyword="bla")

        self._assert_nowarn_collapse_without_weight(coords, warn)

    def test_lat_lon_weighted_aggregator(self, mocker):
        # Collapse latitude coordinate with weighted aggregator without
        # providing weights.
        aggregator = self._aggregator(False)
        coords = ["latitude", "longitude"]

        warn = mocker.patch("warnings.warn")
        self.cube.collapsed(coords, aggregator)

        coords = [coord for coord in coords if "latitude" in coord]
        self._assert_warn_collapse_without_weight(coords, warn)

    def test_lat_lon_weighted_aggregator_with_weights(self, mocker):
        # Collapse latitude coordinate with a weighted aggregators and
        # providing suitable weights.
        weights = np.array([[0.1, 0.5], [0.3, 0.2]])
        aggregator = self._aggregator(True)
        coords = ["latitude", "longitude"]

        warn = mocker.patch("warnings.warn")
        self.cube.collapsed(coords, aggregator, weights=weights)

        self._assert_nowarn_collapse_without_weight(coords, warn)

    def test_lat_lon_weighted_aggregator_alt(self, mocker):
        # Collapse grid_latitude coordinate with weighted aggregator without
        # providing weights.  Tests coordinate matching logic.
        aggregator = self._aggregator(False)
        coords = ["grid_latitude", "grid_longitude"]

        warn = mocker.patch("warnings.warn")
        self.cube.collapsed(coords, aggregator)

        coords = [coord for coord in coords if "latitude" in coord]
        self._assert_warn_collapse_without_weight(coords, warn)

    def test_no_lat_weighted_aggregator_mixed(self, mocker):
        # Collapse grid_latitude and an unmatched coordinate (not lat/lon)
        # with weighted aggregator without providing weights.
        # Tests coordinate matching logic.
        aggregator = self._aggregator(False)
        coords = ["wibble"]

        warn = mocker.patch("warnings.warn")
        self.cube.collapsed(coords, aggregator)

        self._assert_nowarn_collapse_without_weight(coords, warn)


class Test_collapsed_coord_with_3_bounds:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = Cube([1, 2])

        bounds = [[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]]
        lat = AuxCoord([1.0, 2.0], bounds=bounds, standard_name="latitude")
        lon = AuxCoord([1.0, 2.0], bounds=bounds, standard_name="longitude")

        self.cube.add_aux_coord(lat, 0)
        self.cube.add_aux_coord(lon, 0)

    def _assert_warn_cannot_check_contiguity(self, warn):
        # Ensure that warning is raised.
        for coord in ["latitude", "longitude"]:
            msg = (
                f"Cannot check if coordinate is contiguous: Invalid "
                f"operation for '{coord}', with 3 bound(s). Contiguous "
                f"bounds are only defined for 1D coordinates with 2 "
                f"bounds. Metadata may not be fully descriptive for "
                f"'{coord}'. Ignoring bounds."
            )
            assert (
                mock.call(msg, category=IrisVagueMetadataWarning) in warn.call_args_list
            )

    def _assert_cube_as_expected(self, cube):
        """Ensure that cube data and coordinates are as expected."""
        _shared_utils.assert_array_equal(cube.data, np.array(3))

        lat = cube.coord("latitude")
        _shared_utils.assert_array_almost_equal(lat.points, np.array([1.5]))
        _shared_utils.assert_array_almost_equal(lat.bounds, np.array([[1.0, 2.0]]))

        lon = cube.coord("longitude")
        _shared_utils.assert_array_almost_equal(lon.points, np.array([1.5]))
        _shared_utils.assert_array_almost_equal(lon.bounds, np.array([[1.0, 2.0]]))

    def test_collapsed_lat_with_3_bounds(self, mocker):
        """Collapse latitude with 3 bounds."""
        warn = mocker.patch("warnings.warn")
        collapsed_cube = self.cube.collapsed("latitude", SUM)
        self._assert_warn_cannot_check_contiguity(warn)
        self._assert_cube_as_expected(collapsed_cube)

    def test_collapsed_lon_with_3_bounds(self, mocker):
        """Collapse longitude with 3 bounds."""
        warn = mocker.patch("warnings.warn")
        collapsed_cube = self.cube.collapsed("longitude", SUM)
        self._assert_warn_cannot_check_contiguity(warn)
        self._assert_cube_as_expected(collapsed_cube)

    def test_collapsed_lat_lon_with_3_bounds(self, mocker):
        """Collapse latitude and longitude with 3 bounds."""
        warn = mocker.patch("warnings.warn")
        collapsed_cube = self.cube.collapsed(["latitude", "longitude"], SUM)
        self._assert_warn_cannot_check_contiguity(warn)
        self._assert_cube_as_expected(collapsed_cube)


class Test_summary:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = Cube(0)

    def test_cell_datetime_objects(self):
        self.cube.add_aux_coord(AuxCoord(42, units="hours since epoch"))
        summary = self.cube.summary()
        assert "1970-01-02 18:00:00" in summary

    def test_scalar_str_coord(self):
        str_value = "foo"
        self.cube.add_aux_coord(AuxCoord(str_value))
        summary = self.cube.summary()
        assert str_value in summary

    def test_ancillary_variable(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        av = AncillaryVariable([1, 2], "status_flag")
        cube.add_ancillary_variable(av, 0)
        expected_summary = (
            "unknown / (unknown)                 (-- : 2; -- : 3)\n"
            "    Ancillary variables:\n"
            "        status_flag                     x       -"
        )
        assert expected_summary == cube.summary()

    def test_similar_coords(self):
        coord1 = AuxCoord(42, long_name="foo", attributes=dict(bar=np.array([2, 5])))
        coord2 = coord1.copy()
        coord2.attributes = dict(bar="baz")
        for coord in [coord1, coord2]:
            self.cube.add_aux_coord(coord)
        assert "baz" in self.cube.summary()

    def test_long_components(self):
        # Check that components with long names 'stretch' the printout correctly.
        cube = Cube(np.zeros((20, 20, 20)), units=1)
        dimco = DimCoord(np.arange(20), long_name="dimco")
        auxco = AuxCoord(np.zeros(20), long_name="auxco")
        ancil = AncillaryVariable(np.zeros(20), long_name="ancil")
        cellm = CellMeasure(np.zeros(20), long_name="cellm")
        cube.add_dim_coord(dimco, 0)
        cube.add_aux_coord(auxco, 0)
        cube.add_cell_measure(cellm, 1)
        cube.add_ancillary_variable(ancil, 2)

        original_summary = cube.summary()
        long_name = "long_name______________________________________"
        for component in (dimco, auxco, ancil, cellm):
            # For each (type of) component, set a long name so the header columns get shifted.
            old_name = component.name()
            component.rename(long_name)
            new_summary = cube.summary()
            component.rename(old_name)  # Put each back the way it was afterwards

            # Check that the resulting 'stretched' output has dimension columns aligned correctly.
            lines = new_summary.split("\n")
            header = lines[0]
            colon_inds = [i_char for i_char, char in enumerate(header) if char == ":"]
            for line in lines[1:]:
                # Replace all '-' with 'x' to make checking easier, and add a final buffer space.
                line = line.replace("-", "x") + " "
                if " x " in line:
                    # For lines with any columns : check that columns are where expected
                    for col_ind in colon_inds:
                        # Chop out chars before+after each expected column.
                        assert line[col_ind - 1 : col_ind + 2] == " x "

            # Finally also: compare old with new, but replacing new name and ignoring spacing differences
            def collapse_space(string):
                # Replace all multiple spaces with a single space.
                while "  " in string:
                    string = string.replace("  ", " ")
                return string

            assert collapse_space(new_summary).replace(
                long_name, old_name
            ) == collapse_space(original_summary)


class Test_is_compatible:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.test_cube = Cube([1.0])
        self.other_cube = self.test_cube.copy()

    def test_noncommon_array_attrs_compatible(self):
        # Non-common array attributes should be ok.
        self.test_cube.attributes["array_test"] = np.array([1.0, 2, 3])
        assert self.test_cube.is_compatible(self.other_cube)

    def test_matching_array_attrs_compatible(self):
        # Matching array attributes should be ok.
        self.test_cube.attributes["array_test"] = np.array([1.0, 2, 3])
        self.other_cube.attributes["array_test"] = np.array([1.0, 2, 3])
        assert self.test_cube.is_compatible(self.other_cube)

    def test_different_array_attrs_incompatible(self):
        # Differing array attributes should make the cubes incompatible.
        self.test_cube.attributes["array_test"] = np.array([1.0, 2, 3])
        self.other_cube.attributes["array_test"] = np.array([1.0, 2, 777.7])
        assert not self.test_cube.is_compatible(self.other_cube)

    def test_misshaped_array_attrs_incompatible(self):
        # Comparison should avoid broadcast failures and return False.
        self.test_cube.attributes["array_test"] = np.array([1.0, 2, 3])
        self.other_cube.attributes["array_test"] = np.array([1.0, 2])
        assert not self.test_cube.is_compatible(self.other_cube)


class Test_rolling_window:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = Cube(np.arange(6), units="kg")
        self.multi_dim_cube = Cube(np.arange(36).reshape(6, 6))
        val_coord = DimCoord([0, 1, 2, 3, 4, 5], long_name="val", units="s")
        month_coord = AuxCoord(
            ["jan", "feb", "mar", "apr", "may", "jun"], long_name="month"
        )
        extra_coord = AuxCoord([0, 1, 2, 3, 4, 5], long_name="extra")
        self.cube.add_dim_coord(val_coord, 0)
        self.cube.add_aux_coord(month_coord, 0)
        self.multi_dim_cube.add_dim_coord(val_coord, 0)
        self.multi_dim_cube.add_aux_coord(extra_coord, 1)
        self.ancillary_variable = AncillaryVariable([0, 1, 2, 0, 1, 2], long_name="foo")
        self.multi_dim_cube.add_ancillary_variable(self.ancillary_variable, 1)
        self.cell_measure = CellMeasure([0, 1, 2, 0, 1, 2], long_name="bar")
        self.multi_dim_cube.add_cell_measure(self.cell_measure, 1)

        self.mock_agg = mock.Mock(spec=Aggregator, lazy_func=None)
        self.mock_agg.aggregate = mock.Mock(return_value=np.empty([4]))
        self.mock_agg.post_process = mock.Mock(side_effect=lambda x, y, z: x)

    def test_string_coord(self, dataless):
        if dataless:
            self.cube.data = None
        # Rolling window on a cube that contains a string coordinate.
        res_cube = self.cube.rolling_window("val", self.mock_agg, 3)
        val_coord = DimCoord(
            np.array([1, 2, 3, 4]),
            bounds=np.array([[0, 2], [1, 3], [2, 4], [3, 5]]),
            long_name="val",
            units="s",
        )
        month_coord = AuxCoord(
            np.array(["jan|feb|mar", "feb|mar|apr", "mar|apr|may", "apr|may|jun"]),
            bounds=np.array(
                [
                    ["jan", "mar"],
                    ["feb", "apr"],
                    ["mar", "may"],
                    ["apr", "jun"],
                ]
            ),
            long_name="month",
        )
        assert res_cube.coord("val") == val_coord
        assert res_cube.coord("month") == month_coord

    def test_kwargs(self):
        # Rolling window with missing data not tolerated
        window = 2
        self.cube.data = ma.array(
            self.cube.data, mask=([True, False, False, False, True, False])
        )
        res_cube = self.cube.rolling_window("val", iris.analysis.MEAN, window, mdtol=0)
        expected_result = ma.array(
            [-99.0, 1.5, 2.5, -99.0, -99.0],
            mask=[True, False, False, True, True],
            dtype=np.float64,
        )
        _shared_utils.assert_masked_array_equal(expected_result, res_cube.data)

    def test_lazy(self):
        window = 2
        self.cube.data = da.ma.masked_array(
            self.cube.data, mask=([True, False, False, False, True, False])
        )
        res_cube = self.cube.rolling_window("val", iris.analysis.MEAN, window, mdtol=0)
        assert self.cube.has_lazy_data()
        assert res_cube.has_lazy_data()
        expected_result = ma.array(
            [-99.0, 1.5, 2.5, -99.0, -99.0],
            mask=[True, False, False, True, True],
            dtype=np.float64,
        )
        _shared_utils.assert_masked_array_equal(expected_result, res_cube.data)

    def test_lazy_aux_coord(self):
        window = 2
        self.cube.add_aux_coord(AuxCoord(da.arange(6), long_name="lazy_extra"), 0)
        res_cube = self.cube.rolling_window("val", iris.analysis.MEAN, window, mdtol=0)
        result_coord = res_cube.coord("lazy_extra")
        assert result_coord.has_lazy_points()
        assert result_coord.has_lazy_bounds()
        expected = AuxCoord(
            np.array([0.5, 1.5, 2.5, 3.5, 4.5]),
            bounds=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]),
            long_name="lazy_extra",
        )
        assert result_coord == expected

    def test_ancillary_variables_and_cell_measures_kept(self, dataless):
        if dataless:
            self.cube.data = None
        res_cube = self.multi_dim_cube.rolling_window("val", self.mock_agg, 3)
        assert res_cube.ancillary_variables() == [self.ancillary_variable]
        assert res_cube.cell_measures() == [self.cell_measure]

    def test_ancillary_variables_and_cell_measures_removed(self, dataless):
        if dataless:
            self.cube.data = None
        res_cube = self.multi_dim_cube.rolling_window("extra", self.mock_agg, 3)
        assert res_cube.ancillary_variables() == []
        assert res_cube.cell_measures() == []

    def test_weights_arr(self):
        weights = np.array([0, 0, 1, 0, 2])
        res_cube = self.cube.rolling_window("val", SUM, 5, weights=weights)
        _shared_utils.assert_array_equal(res_cube.data, [10, 13])
        assert res_cube.units == "kg"

    def test_weights_cube(self):
        weights = Cube([0, 0, 1, 0, 2], units="m2")
        res_cube = self.cube.rolling_window("val", SUM, 5, weights=weights)
        _shared_utils.assert_array_equal(res_cube.data, [10, 13])
        assert res_cube.units == "kg m2"

    def test_weights_str(self, dataless):
        if dataless:
            self.cube.data = None
        weights = "val"
        res_cube = self.cube.rolling_window("val", SUM, 6, weights=weights)
        if not dataless:
            _shared_utils.assert_array_equal(res_cube.data, [55])
        assert res_cube.units == "kg s"

    def test_weights_dim_coord(self, dataless):
        if dataless:
            self.cube.data = None
        weights = self.cube.coord("val")
        res_cube = self.cube.rolling_window("val", SUM, 6, weights=weights)
        if not dataless:
            _shared_utils.assert_array_equal(res_cube.data, [55])
        assert res_cube.units == "kg s"

    def test_step(self):
        res_cube = self.cube.rolling_window("val", SUM, 3, step=2)
        _shared_utils.assert_array_equal(res_cube.data, [3, 9])

    def test_invalid_step(self):
        with pytest.raises(ValueError, match="`step` must be at least 1."):
            self.cube.rolling_window("val", SUM, 3, step=0)

    def test_step_coord(self, dataless):
        if dataless:
            self.cube.data = None
        # Rolling window with a step applied to the coordinates.
        res_cube = self.cube.rolling_window("val", self.mock_agg, 3, step=2)
        val_coord = DimCoord(
            np.array([1, 3]),
            bounds=np.array([[0, 2], [2, 4]]),
            long_name="val",
            units="s",
        )
        month_coord = AuxCoord(
            np.array(["jan|feb|mar", "mar|apr|may"]),
            bounds=np.array(
                [
                    ["jan", "mar"],
                    ["mar", "may"],
                ]
            ),
            long_name="month",
        )
        assert res_cube.coord("val") == val_coord
        assert res_cube.coord("month") == month_coord


class Test_slices_dim_order:
    """Test the capability of iris.cube.Cube.slices().

    Test the capability of iris.cube.Cube.slices(), including its
    ability to correctly re-order the dimensions.
    """

    @pytest.fixture(
        autouse=True,
        params=[(np.array([[[[8.0]]]]), None), (None, (1, 1, 1, 1))],
        ids=["with data", "dataless"],
    )
    def _setup(self, request):
        """Setup a 4D iris cube, each dimension is length 1.
        The dimensions are;
            dim1: time
            dim2: height
            dim3: latitude
            dim4: longitude.
        """
        data, shape = request.param
        self.cube = iris.cube.Cube(data=data, shape=shape)
        self.cube.add_dim_coord(iris.coords.DimCoord([0], "time"), [0])
        self.cube.add_dim_coord(iris.coords.DimCoord([0], "height"), [1])
        self.cube.add_dim_coord(iris.coords.DimCoord([0], "latitude"), [2])
        self.cube.add_dim_coord(iris.coords.DimCoord([0], "longitude"), [3])

    def expected_cube_setup(self, dim1name, dim2name, dim3name):
        """expected_cube_setup.

        input:
        ------
            dim1name: str
                name of the first dimension coordinate
            dim2name: str
                name of the second dimension coordinate
            dim3name: str
                name of the third dimension coordinate
        output:
        ------
            cube: iris cube
                iris cube with the specified axis holding the data 8
        """
        dataless = self.cube.is_dataless()
        if dataless:
            data = None
            shape = (1, 1, 1)
        else:
            data = np.array([[[8.0]]])
            shape = None
        cube = iris.cube.Cube(data=data, shape=shape)
        cube.add_dim_coord(iris.coords.DimCoord([0], dim1name), [0])
        cube.add_dim_coord(iris.coords.DimCoord([0], dim2name), [1])
        cube.add_dim_coord(iris.coords.DimCoord([0], dim3name), [2])
        return cube

    def check_order(self, dim1, dim2, dim3, dim_to_remove):
        """check_order.

        Does two things:
        (1) slices the 4D cube in dim1, dim2, dim3 (and removes the scalar
        coordinate) and
        (2) sets up a 3D cube with dim1, dim2, dim3.
        input:
        -----
            dim1: str
                name of first dimension
            dim2: str
                name of second dimension
            dim3: str
                name of third dimension
            dim_to_remove: str
                name of the dimension that transforms into a scalar coordinate
                when slicing the cube.
        output:
        ------
            sliced_cube: 3D cube
                the cube that results if slicing the original cube
            expected_cube: 3D cube
                a cube set up with the axis corresponding to the dims
        """
        sliced_cube = next(self.cube.slices([dim1, dim2, dim3]))
        sliced_cube.remove_coord(dim_to_remove)
        expected_cube = self.expected_cube_setup(dim1, dim2, dim3)
        assert sliced_cube == expected_cube

    def test_all_permutations(self):
        for perm in permutations(["time", "height", "latitude", "longitude"]):
            self.check_order(*perm)


@_shared_utils.skip_data
class Test_slices_over:
    @pytest.fixture(autouse=True, params=[False, True], ids=["with data", "dataless"])
    def _setup(self, request):
        dataless = request.param
        self.cube = stock.realistic_4d()[:, :7, :10, :10]
        if dataless:
            self.cube.data = None
        # Define expected iterators for 1D and 2D test cases.
        self.exp_iter_1d = range(len(self.cube.coord("model_level_number").points))
        self.exp_iter_2d = np.ndindex(6, 7, 1, 1)
        # Define maximum number of interactions for particularly long
        # (and so time-consuming) iterators.
        self.long_iterator_max = 5

    def test_1d_slice_coord_given(self):
        res = self.cube.slices_over(self.cube.coord("model_level_number"))
        for i, res_cube in zip(self.exp_iter_1d, res):
            expected = self.cube[:, i]
            assert res_cube == expected

    def test_1d_slice_nonexistent_coord_given(self):
        with pytest.raises(CoordinateNotFoundError):
            _ = self.cube.slices_over(self.cube.coord("wibble"))

    def test_1d_slice_coord_name_given(self):
        res = self.cube.slices_over("model_level_number")
        for i, res_cube in zip(self.exp_iter_1d, res):
            expected = self.cube[:, i]
            assert res_cube == expected

    def test_1d_slice_nonexistent_coord_name_given(self):
        with pytest.raises(CoordinateNotFoundError):
            _ = self.cube.slices_over("wibble")

    def test_1d_slice_dimension_given(self):
        res = self.cube.slices_over(1)
        for i, res_cube in zip(self.exp_iter_1d, res):
            expected = self.cube[:, i]
            assert res_cube == expected

    def test_1d_slice_nonexistent_dimension_given(self):
        with pytest.raises(ValueError, match="iterator over a dimension"):
            _ = self.cube.slices_over(self.cube.ndim + 1)

    def test_2d_slice_coord_given(self):
        # Slicing over these two dimensions returns 42 2D cubes, so only check
        # cubes up to `self.long_iterator_max` to keep test runtime sensible.
        res = self.cube.slices_over(
            [self.cube.coord("time"), self.cube.coord("model_level_number")]
        )
        for ct in range(self.long_iterator_max):
            indices = list(next(self.exp_iter_2d))
            # Replace the dimensions not iterated over with spanning slices.
            indices[2] = indices[3] = slice(None)
            expected = self.cube[tuple(indices)]
            assert next(res) == expected

    def test_2d_slice_nonexistent_coord_given(self):
        with pytest.raises(CoordinateNotFoundError):
            _ = self.cube.slices_over(
                [self.cube.coord("time"), self.cube.coord("wibble")]
            )

    def test_2d_slice_coord_name_given(self):
        # Slicing over these two dimensions returns 42 2D cubes, so only check
        # cubes up to `self.long_iterator_max` to keep test runtime sensible.
        res = self.cube.slices_over(["time", "model_level_number"])
        for ct in range(self.long_iterator_max):
            indices = list(next(self.exp_iter_2d))
            # Replace the dimensions not iterated over with spanning slices.
            indices[2] = indices[3] = slice(None)
            expected = self.cube[tuple(indices)]
            assert next(res) == expected

    def test_2d_slice_nonexistent_coord_name_given(self):
        with pytest.raises(CoordinateNotFoundError):
            _ = self.cube.slices_over(["time", "wibble"])

    def test_2d_slice_dimension_given(self):
        # Slicing over these two dimensions returns 42 2D cubes, so only check
        # cubes up to `self.long_iterator_max` to keep test runtime sensible.
        res = self.cube.slices_over([0, 1])
        for ct in range(self.long_iterator_max):
            indices = list(next(self.exp_iter_2d))
            # Replace the dimensions not iterated over with spanning slices.
            indices[2] = indices[3] = slice(None)
            expected = self.cube[tuple(indices)]
            assert next(res) == expected

    def test_2d_slice_reversed_dimension_given(self):
        # Confirm that reversing the order of the dimensions returns the same
        # results as the above test.
        res = self.cube.slices_over([1, 0])
        for ct in range(self.long_iterator_max):
            indices = list(next(self.exp_iter_2d))
            # Replace the dimensions not iterated over with spanning slices.
            indices[2] = indices[3] = slice(None)
            expected = self.cube[tuple(indices)]
            assert next(res) == expected

    def test_2d_slice_nonexistent_dimension_given(self):
        with pytest.raises(ValueError, match="iterator over a dimension"):
            _ = self.cube.slices_over([0, self.cube.ndim + 1])

    def test_multidim_slice_coord_given(self):
        # Slicing over surface altitude returns 10x10 2D cubes, so only check
        # cubes up to `self.long_iterator_max` to keep test runtime sensible.
        res = self.cube.slices_over("surface_altitude")
        # Define special ndindex iterator for the different dims sliced over.
        nditer = np.ndindex(1, 1, 10, 10)
        for ct in range(self.long_iterator_max):
            indices = list(next(nditer))
            # Replace the dimensions not iterated over with spanning slices.
            indices[0] = indices[1] = slice(None)
            expected = self.cube[tuple(indices)]
            assert next(res) == expected

    def test_duplicate_coordinate_given(self):
        res = self.cube.slices_over([1, 1])
        for i, res_cube in zip(self.exp_iter_1d, res):
            expected = self.cube[:, i]
            assert res_cube == expected

    def test_non_orthogonal_coordinates_given(self):
        res = self.cube.slices_over(["model_level_number", "sigma"])
        for i, res_cube in zip(self.exp_iter_1d, res):
            expected = self.cube[:, i]
            assert res_cube == expected

    def test_nodimension(self):
        # Slicing over no dimension should return the whole cube.
        res = self.cube.slices_over([])
        assert next(res) == self.cube


def create_cube(lon_min, lon_max, bounds=False, dataless=False):
    n_lons = max(lon_min, lon_max) - min(lon_max, lon_min)
    data = np.arange(4 * 3 * n_lons, dtype="f4").reshape(4, 3, -1)
    if dataless:
        shape = data.shape
        data = None
    else:
        shape = None
        data = as_lazy_data(data)
    cube = Cube(data=data, standard_name="x_wind", units="ms-1", shape=shape)
    cube.add_dim_coord(
        iris.coords.DimCoord([0, 20, 40, 80], long_name="level_height", units="m"),
        0,
    )
    cube.add_aux_coord(
        iris.coords.AuxCoord([1.0, 0.9, 0.8, 0.6], long_name="sigma", units="1"),
        0,
    )
    cube.add_dim_coord(
        iris.coords.DimCoord([-45, 0, 45], "latitude", units="degrees"), 1
    )
    step = 1 if lon_max > lon_min else -1
    circular = abs(lon_max - lon_min) == 360
    cube.add_dim_coord(
        iris.coords.DimCoord(
            np.arange(lon_min, lon_max, step),
            "longitude",
            units="degrees",
            circular=circular,
        ),
        2,
    )
    cube.add_cell_measure(
        iris.coords.CellMeasure(
            np.arange(0, n_lons * 3).reshape(3, -1),
            "cell_area",
            units="m2",
        ),
        data_dims=[1, 2],
    )
    cube.add_ancillary_variable(
        iris.coords.AncillaryVariable(
            np.arange(0, n_lons * 3).reshape(3, -1),
            "land_area_fraction",
            units="%",
        ),
        data_dims=[1, 2],
    )
    if bounds:
        cube.coord("longitude").guess_bounds()
    cube.add_aux_coord(
        iris.coords.AuxCoord(
            np.arange(3 * n_lons).reshape(3, -1) * 10,
            "surface_altitude",
            units="m",
        ),
        [1, 2],
    )
    cube.add_aux_factory(
        iris.aux_factory.HybridHeightFactory(
            cube.coord("level_height"),
            cube.coord("sigma"),
            cube.coord("surface_altitude"),
        )
    )
    return cube


# Ensure all the other coordinates and factories are correctly preserved.
class Test_intersection__Metadata:
    def test_metadata(self, request):
        cube = create_cube(0, 360)
        result = cube.intersection(longitude=(170, 190))
        _shared_utils.assert_CML(request, result, approx_data=True)

    def test_metadata_wrapped(self, request):
        cube = create_cube(-180, 180)
        result = cube.intersection(longitude=(170, 190))
        _shared_utils.assert_CML(request, result, approx_data=True)


# Explicitly check the handling of `circular` on the result.
class Test_intersection__Circular:
    def test_regional(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(170, 190))
        assert not result.coord("longitude").circular

    def test_regional_wrapped(self, dataless):
        cube = create_cube(-180, 180, dataless=dataless)
        result = cube.intersection(longitude=(170, 190))
        assert not result.coord("longitude").circular

    def test_global(self, dataless):
        cube = create_cube(-180, 180, dataless=dataless)
        result = cube.intersection(longitude=(-180, 180))
        assert result.coord("longitude").circular

    def test_global_wrapped(self, dataless):
        cube = create_cube(-180, 180, dataless=dataless)
        result = cube.intersection(longitude=(10, 370))
        assert result.coord("longitude").circular


# Check the various error conditions.
class Test_intersection__Invalid:
    def test_reversed_min_max(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        msg = "minimum greater than maximum"
        with pytest.raises(ValueError, match=msg):
            cube.intersection(longitude=(30, 10))

    def test_dest_too_large(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        msg = "requested range greater than coordinate's unit's modulus"
        with pytest.raises(ValueError, match=msg):
            cube.intersection(longitude=(30, 500))

    def test_src_too_large(self, dataless):
        cube = create_cube(0, 400, dataless=dataless)
        msg = "coordinate's range greater than coordinate's unit's modulus"
        with pytest.raises(ValueError, match=msg):
            cube.intersection(longitude=(10, 30))

    def test_missing_coord(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        with pytest.raises(iris.exceptions.CoordinateNotFoundError):
            cube.intersection(parrots=(10, 30))

    def test_multi_dim_coord(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        with pytest.raises(iris.exceptions.CoordinateMultiDimError):
            cube.intersection(surface_altitude=(10, 30))

    def test_null_region(self, dataless):
        # 10 <= v < 10
        cube = create_cube(0, 360, dataless=dataless)
        with pytest.raises(IndexError):
            cube.intersection(longitude=(10, 10, False, False))


class Test_intersection__Lazy:
    def test_real_data(self):
        cube = create_cube(0, 360)
        cube.data
        result = cube.intersection(longitude=(170, 190))
        assert not result.has_lazy_data()
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(170, 191)
        )
        assert result.data[0, 0, 0] == 170
        assert result.data[0, 0, -1] == 190

    def test_real_data_wrapped(self):
        cube = create_cube(-180, 180)
        cube.data
        result = cube.intersection(longitude=(170, 190))
        assert not result.has_lazy_data()
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(170, 191)
        )
        assert result.data[0, 0, 0] == 350
        assert result.data[0, 0, -1] == 10

    def test_lazy_data(self):
        cube = create_cube(0, 360)
        result = cube.intersection(longitude=(170, 190))
        assert result.has_lazy_data()
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(170, 191)
        )
        assert result.data[0, 0, 0] == 170
        assert result.data[0, 0, -1] == 190

    def test_lazy_data_wrapped(self):
        cube = create_cube(-180, 180)
        result = cube.intersection(longitude=(170, 190))
        assert result.has_lazy_data()
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(170, 191)
        )
        assert result.data[0, 0, 0] == 350
        assert result.data[0, 0, -1] == 10


class Test_intersection_Points:
    def test_ignore_bounds(self, dataless):
        cube = create_cube(0, 30, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(9.5, 12.5), ignore_bounds=True)
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(10, 13)
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [9.5, 10.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [11.5, 12.5]
        )


# Check what happens with a regional, points-only circular intersection
# coordinate.
class Test_intersection__RegionalSrcModulus:
    def test_request_subset(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(45, 50))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(45, 51)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(5, 11))

    def test_request_left(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(35, 45))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(40, 46)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(0, 6))

    def test_request_right(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(55, 65))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(55, 60)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(15, 20))

    def test_request_superset(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(35, 65))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(40, 60)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(0, 20))

    def test_request_subset_modulus(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(45 + 360, 50 + 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(45 + 360, 51 + 360)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(5, 11))

    def test_request_left_modulus(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(35 + 360, 45 + 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(40 + 360, 46 + 360)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(0, 6))

    def test_request_right_modulus(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(55 + 360, 65 + 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(55 + 360, 60 + 360)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(15, 20))

    def test_request_superset_modulus(self, dataless):
        cube = create_cube(40, 60, dataless=dataless)
        result = cube.intersection(longitude=(35 + 360, 65 + 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, np.arange(40 + 360, 60 + 360)
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.arange(0, 20))

    def test_tolerance_f4(self, dataless):
        cube = create_cube(0, 5, dataless=dataless)
        cube.coord("longitude").points = np.array(
            [0.0, 3.74999905, 7.49999809, 11.24999714, 14.99999619], dtype="f4"
        )
        result = cube.intersection(longitude=(0, 5))
        _shared_utils.assert_array_almost_equal(
            result.coord("longitude").points, np.array([0.0, 3.74999905])
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.array([0, 1]))

    def test_tolerance_f8(self, dataless):
        cube = create_cube(0, 5, dataless=dataless)
        cube.coord("longitude").points = np.array(
            [0.0, 3.74999905, 7.49999809, 11.24999714, 14.99999619], dtype="f8"
        )
        result = cube.intersection(longitude=(0, 5))
        _shared_utils.assert_array_almost_equal(
            result.coord("longitude").points, np.array([0.0, 3.74999905])
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data[0, 0], np.array([0, 1]))


# Check what happens with a global, points-only circular intersection
# coordinate.
class Test_intersection__GlobalSrcModulus:
    def test_global_wrapped_extreme_increasing_base_period(self, dataless):
        # Ensure that we can correctly handle points defined at (base + period)
        cube = create_cube(-180.0, 180.0, dataless=dataless)
        lons = cube.coord("longitude")
        # Redefine longitude so that points at (base + period)
        lons.points = np.linspace(-180.0, 180, lons.points.size)
        result = cube.intersection(longitude=(lons.points.min(), lons.points.max()))
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, cube.data)

    def test_global_wrapped_extreme_decreasing_base_period(self, dataless):
        # Ensure that we can correctly handle points defined at (base + period)
        cube = create_cube(180.0, -180.0, dataless=dataless)
        lons = cube.coord("longitude")
        # Redefine longitude so that points at (base + period)
        lons.points = np.linspace(180.0, -180.0, lons.points.size)
        result = cube.intersection(longitude=(lons.points.min(), lons.points.max()))
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, cube.data)

    def test_global(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(0, 360))
        assert result.coord("longitude").points[0] == 0
        assert result.coord("longitude").points[-1] == 359
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 0
            assert result.data[0, 0, -1] == 359

    def test_global_wrapped(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(-180, 180))
        assert result.coord("longitude").points[0] == -180
        assert result.coord("longitude").points[-1] == 179
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 180
            assert result.data[0, 0, -1] == 179

    def test_aux_coord(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        cube.replace_coord(iris.coords.AuxCoord.from_coord(cube.coord("longitude")))
        result = cube.intersection(longitude=(0, 360))
        assert result.coord("longitude").points[0] == 0
        assert result.coord("longitude").points[-1] == 359
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 0
            assert result.data[0, 0, -1] == 359

    def test_aux_coord_wrapped(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        cube.replace_coord(iris.coords.AuxCoord.from_coord(cube.coord("longitude")))
        result = cube.intersection(longitude=(-180, 180))
        assert result.coord("longitude").points[0] == 0
        assert result.coord("longitude").points[-1] == -1
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 0
            assert result.data[0, 0, -1] == 359

    def test_aux_coord_non_contiguous_wrapped(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        coord = iris.coords.AuxCoord.from_coord(cube.coord("longitude"))
        coord.points = (coord.points * 1.5) % 360
        cube.replace_coord(coord)
        result = cube.intersection(longitude=(-90, 90))
        assert result.coord("longitude").points[0] == 0
        assert result.coord("longitude").points[-1] == 90
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 0
            assert result.data[0, 0, -1] == 300

    def test_decrementing(self, dataless):
        cube = create_cube(360, 0, dataless=dataless)
        result = cube.intersection(longitude=(40, 60))
        assert result.coord("longitude").points[0] == 60
        assert result.coord("longitude").points[-1] == 40
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 300
            assert result.data[0, 0, -1] == 320

    def test_decrementing_wrapped(self, dataless):
        cube = create_cube(360, 0, dataless=dataless)
        result = cube.intersection(longitude=(-10, 10))
        assert result.coord("longitude").points[0] == 10
        assert result.coord("longitude").points[-1] == -10
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_no_wrap_after_modulus(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(170 + 360, 190 + 360))
        assert result.coord("longitude").points[0] == 170 + 360
        assert result.coord("longitude").points[-1] == 190 + 360
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 170
            assert result.data[0, 0, -1] == 190

    def test_wrap_after_modulus(self, dataless):
        cube = create_cube(-180, 180, dataless=dataless)
        result = cube.intersection(longitude=(170 + 360, 190 + 360))
        assert result.coord("longitude").points[0] == 170 + 360
        assert result.coord("longitude").points[-1] == 190 + 360
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_select_by_coord(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        coord = iris.coords.DimCoord(0, "longitude", units="degrees")
        result = cube.intersection(iris.coords.CoordExtent(coord, 10, 30))
        assert result.coord("longitude").points[0] == 10
        assert result.coord("longitude").points[-1] == 30
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 10
            assert result.data[0, 0, -1] == 30

    def test_inclusive_exclusive(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(170, 190, True, False))
        assert result.coord("longitude").points[0] == 170
        assert result.coord("longitude").points[-1] == 189
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 170
            assert result.data[0, 0, -1] == 189

    def test_exclusive_inclusive(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(170, 190, False))
        assert result.coord("longitude").points[0] == 171
        assert result.coord("longitude").points[-1] == 190
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 171
            assert result.data[0, 0, -1] == 190

    def test_exclusive_exclusive(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(170, 190, False, False))
        assert result.coord("longitude").points[0] == 171
        assert result.coord("longitude").points[-1] == 189
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 171
            assert result.data[0, 0, -1] == 189

    def test_single_point(self, dataless):
        # 10 <= v <= 10
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(10, 10))
        assert result.coord("longitude").points[0] == 10
        assert result.coord("longitude").points[-1] == 10
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 10
            assert result.data[0, 0, -1] == 10

    def test_two_points(self, dataless):
        # -1.5 <= v <= 0.5
        cube = create_cube(0, 360, dataless=dataless)
        result = cube.intersection(longitude=(-1.5, 0.5))
        assert result.coord("longitude").points[0] == -1
        assert result.coord("longitude").points[-1] == 0
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 359
            assert result.data[0, 0, -1] == 0

    def test_wrap_radians(self, dataless):
        cube = create_cube(0, 360, dataless=dataless)
        cube.coord("longitude").convert_units("radians")
        result = cube.intersection(longitude=(-1, 0.5))
        _shared_utils.assert_array_all_close(
            result.coord("longitude").points, np.arange(-57, 29) * np.pi / 180
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 303
            assert result.data[0, 0, -1] == 28

    def test_tolerance_bug(self, dataless):
        # Floating point changes introduced by wrapping mean
        # the resulting coordinate values are not equal to their
        # equivalents. This led to a bug that this test checks.
        cube = create_cube(0, 400, dataless=dataless)
        cube.coord("longitude").points = np.linspace(-179.55, 179.55, 400)
        result = cube.intersection(longitude=(125, 145))
        _shared_utils.assert_array_almost_equal(
            result.coord("longitude").points,
            cube.coord("longitude").points[339:361],
        )

    def test_tolerance_bug_wrapped(self, dataless):
        cube = create_cube(0, 400, dataless=dataless)
        cube.coord("longitude").points = np.linspace(-179.55, 179.55, 400)
        result = cube.intersection(longitude=(-190, -170))
        # Expected result is the last 11 and first 11 points.
        expected = np.append(
            cube.coord("longitude").points[389:] - 360.0,
            cube.coord("longitude").points[:11],
        )
        _shared_utils.assert_array_almost_equal(
            result.coord("longitude").points, expected
        )


# Check what happens with a global, points-and-bounds circular
# intersection coordinate.
class Test_intersection__ModulusBounds:
    def test_global_wrapped_extreme_increasing_base_period(self, dataless):
        # Ensure that we can correctly handle bounds defined at (base + period)
        cube = create_cube(-180.0, 180.0, bounds=True, dataless=dataless)
        lons = cube.coord("longitude")
        result = cube.intersection(longitude=(lons.bounds.min(), lons.bounds.max()))
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, cube.data)

    def test_global_wrapped_extreme_decreasing_base_period(self, dataless):
        # Ensure that we can correctly handle bounds defined at (base + period)
        cube = create_cube(180.0, -180.0, bounds=True, dataless=dataless)
        lons = cube.coord("longitude")
        result = cube.intersection(longitude=(lons.bounds.min(), lons.bounds.max()))
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, cube.data)

    def test_misaligned_points_inside(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(169.75, 190.25))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [169.5, 170.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [189.5, 190.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 170
            assert result.data[0, 0, -1] == 190

    def test_misaligned_points_outside(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(170.25, 189.75))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [169.5, 170.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [189.5, 190.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 170
            assert result.data[0, 0, -1] == 190

    def test_misaligned_bounds(self, dataless):
        cube = create_cube(-180, 180, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0, 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-0.5, 0.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [358.5, 359.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 180
            assert result.data[0, 0, -1] == 179

    def test_misaligned_bounds_decreasing(self, dataless):
        cube = create_cube(180, -180, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0, 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [359.5, 358.5]
        )
        _shared_utils.assert_array_equal(result.coord("longitude").points[-1], 0)
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [0.5, -0.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 181
            assert result.data[0, 0, -1] == 180

    def test_aligned_inclusive(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(170.5, 189.5))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [169.5, 170.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [189.5, 190.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 170
            assert result.data[0, 0, -1] == 190

    def test_aligned_exclusive(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(170.5, 189.5, False, False))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [170.5, 171.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [188.5, 189.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 171
            assert result.data[0, 0, -1] == 189

    def test_aligned_bounds_at_modulus(self, dataless):
        cube = create_cube(-179.5, 180.5, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0, 360))
        _shared_utils.assert_array_equal(result.coord("longitude").bounds[0], [0, 1])
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [359, 360]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 180
            assert result.data[0, 0, -1] == 179

    def test_negative_aligned_bounds_at_modulus(self, dataless):
        cube = create_cube(0.5, 360.5, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-180, 180))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-180, -179]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [179, 180]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 180
            assert result.data[0, 0, -1] == 179

    def test_negative_misaligned_points_inside(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-10.25, 10.25))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-10.5, -9.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [9.5, 10.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_negative_misaligned_points_outside(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-9.75, 9.75))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-10.5, -9.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [9.5, 10.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_negative_aligned_inclusive(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-10.5, 10.5))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-11.5, -10.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [10.5, 11.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 349
            assert result.data[0, 0, -1] == 11

    def test_negative_aligned_exclusive(self, dataless):
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-10.5, 10.5, False, False))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [-10.5, -9.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [9.5, 10.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_decrementing(self, dataless):
        cube = create_cube(360, 0, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(40, 60))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [60.5, 59.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [40.5, 39.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 300
            assert result.data[0, 0, -1] == 320

    def test_decrementing_wrapped(self, dataless):
        cube = create_cube(360, 0, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(-10, 10))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [10.5, 9.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [-9.5, -10.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 350
            assert result.data[0, 0, -1] == 10

    def test_numerical_tolerance(self, dataless):
        # test the tolerance on the coordinate value is not causing a
        # modulus wrapping
        cube = create_cube(28.5, 68.5, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(27.74, 68.61))
        result_lons = result.coord("longitude")
        _shared_utils.assert_array_almost_equal(result_lons.points[0], 28.5)
        _shared_utils.assert_array_almost_equal(result_lons.points[-1], 67.5)
        dtype = result_lons.dtype
        _shared_utils.assert_array_almost_equal(
            result_lons.bounds[0], np.array([28.0, 29.0], dtype=dtype)
        )
        _shared_utils.assert_array_almost_equal(
            result_lons.bounds[-1], np.array([67.0, 68.0], dtype=dtype)
        )

    def test_numerical_tolerance_wrapped(self, dataless):
        # test the tolerance on the coordinate value causes modulus wrapping
        # where appropriate
        cube = create_cube(0.5, 3600.5, bounds=True, dataless=dataless)
        lons = cube.coord("longitude")
        lons.points = lons.points / 10
        lons.bounds = lons.bounds / 10
        result = cube.intersection(longitude=(-60, 60))
        result_lons = result.coord("longitude")
        _shared_utils.assert_array_almost_equal(result_lons.points[0], -60.05)
        _shared_utils.assert_array_almost_equal(result_lons.points[-1], 60.05)
        dtype = result_lons.dtype
        _shared_utils.assert_array_almost_equal(
            result_lons.bounds[0], np.array([-60.1, -60.0], dtype=dtype)
        )
        _shared_utils.assert_array_almost_equal(
            result_lons.bounds[-1], np.array([60.0, 60.1], dtype=dtype)
        )

    def test_ignore_bounds_wrapped(self, dataless):
        # Test `ignore_bounds` fully ignores bounds when wrapping
        cube = create_cube(0, 360, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(10.25, 370.25), ignore_bounds=True)
        # Expect points 11..370 not bounds [9.5, 10.5] .. [368.5, 369.5]
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [10.5, 11.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [369.5, 370.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 11
            assert result.data[0, 0, -1] == 10

    def test_within_cell(self, dataless):
        # Test cell is included when it entirely contains the requested range
        cube = create_cube(0, 10, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0.7, 0.8))
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [0.5, 1.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [0.5, 1.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 1
            assert result.data[0, 0, -1] == 1

    def test_threshold_half(self, dataless):
        cube = create_cube(0, 10, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(1, 6.999), threshold=0.5)
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [0.5, 1.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [5.5, 6.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 1
            assert result.data[0, 0, -1] == 6

    def test_threshold_full(self, dataless):
        cube = create_cube(0, 10, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0.5, 7.499), threshold=1)
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [0.5, 1.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [5.5, 6.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 1
            assert result.data[0, 0, -1] == 6

    def test_threshold_wrapped(self, dataless):
        # Test that a cell is wrapped to `maximum` if required to exceed
        # the threshold
        cube = create_cube(-180, 180, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0.4, 360.4), threshold=0.2)
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [0.5, 1.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [359.5, 360.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 181
            assert result.data[0, 0, -1] == 180

    def test_threshold_wrapped_gap(self, dataless):
        # Test that a cell is wrapped to `maximum` if required to exceed
        # the threshold (even with a gap in the range)
        cube = create_cube(-180, 180, bounds=True, dataless=dataless)
        result = cube.intersection(longitude=(0.4, 360.35), threshold=0.2)
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[0], [0.5, 1.5]
        )
        _shared_utils.assert_array_equal(
            result.coord("longitude").bounds[-1], [359.5, 360.5]
        )
        if dataless:
            assert result.data is None
        else:
            assert result.data[0, 0, 0] == 181
            assert result.data[0, 0, -1] == 180

    @pytest.mark.parametrize("decreasing", [False, True])
    def test_threshold_wrapped_first_edge_cell(self, decreasing):
        # A threshold that moves only the edge cell next to `minimum` up by
        # the modulus must roll that cell to the other end (#7391).
        points = np.array([0.0, 120.0, 240.0])
        bounds = np.array([[-60.0, 60.0], [60.0, 180.0], [180.0, 300.0]])
        data = np.array([10.0, 20.0, 30.0])
        if decreasing:
            points, bounds, data = points[::-1], bounds[::-1, ::-1], data[::-1]
        coord = iris.coords.DimCoord(
            points,
            standard_name="longitude",
            units="degrees",
            bounds=bounds,
            circular=True,
        )
        cube = Cube(data)
        cube.add_dim_coord(coord, 0)
        result = cube.intersection(longitude=(30.0, 390.0), threshold=0.5)
        expected_points = [120.0, 240.0, 360.0]
        expected_data = [20.0, 30.0, 10.0]
        if decreasing:
            expected_points, expected_data = expected_points[::-1], expected_data[::-1]
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, expected_points
        )
        _shared_utils.assert_array_equal(result.data, expected_data)


def unrolled_cube(dataless=False):
    if dataless:
        data = None
        shape = (5,)
    else:
        data = np.arange(5, dtype="f4")
        shape = None
    cube = Cube(data=data, shape=shape)
    cube.add_aux_coord(
        iris.coords.AuxCoord([5.0, 10.0, 8.0, 5.0, 3.0], "longitude", units="degrees"),
        0,
    )
    cube.add_aux_coord(
        iris.coords.AuxCoord([1.0, 3.0, -2.0, -1.0, -4.0], "latitude"), 0
    )
    return cube


# Check what happens with a "unrolled" scatter-point data with a circular
# intersection coordinate.


class Test_intersection__ScatterModulus:
    def test_subset(self, dataless):
        cube = unrolled_cube(dataless)
        result = cube.intersection(longitude=(5, 8))
        _shared_utils.assert_array_equal(result.coord("longitude").points, [5, 8, 5])
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, [0, 2, 3])

    def test_subset_wrapped(self, dataless):
        cube = unrolled_cube(dataless)
        result = cube.intersection(longitude=(5 + 360, 8 + 360))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, [365, 368, 365]
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, [0, 2, 3])

    def test_superset(self, dataless):
        cube = unrolled_cube(dataless)
        result = cube.intersection(longitude=(0, 15))
        _shared_utils.assert_array_equal(
            result.coord("longitude").points, [5, 10, 8, 5, 3]
        )
        if dataless:
            assert result.data is None
        else:
            _shared_utils.assert_array_equal(result.data, np.arange(5))


# Test the API of the cube interpolation method.
class Test_interpolate:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = stock.simple_2d()

        self.scheme = mock.Mock(name="interpolation scheme")
        self.interpolator = mock.Mock(name="interpolator")
        self.interpolator.return_value = mock.sentinel.RESULT
        self.scheme.interpolator.return_value = self.interpolator
        self.collapse_coord = True

    def test_api(self):
        sample_points = (("foo", 0.5), ("bar", 0.6))
        result = self.cube.interpolate(sample_points, self.scheme, self.collapse_coord)
        self.scheme.interpolator.assert_called_once_with(self.cube, ("foo", "bar"))
        self.interpolator.assert_called_once_with(
            (0.5, 0.6), collapse_scalar=self.collapse_coord
        )
        assert result is mock.sentinel.RESULT


class Test_regrid:
    def test(self):
        # Test that Cube.regrid() just defers to the regridder of the
        # given scheme.

        # Define a fake scheme and its associated regridder which just
        # capture their arguments and return them in place of the
        # regridded cube.
        class FakeRegridder:
            def __init__(self, *args):
                self.args = args

            def __call__(self, cube):
                return self.args + (cube,)

        class FakeScheme:
            def regridder(self, src, target):
                return FakeRegridder(self, src, target)

        cube = Cube(0)
        scheme = FakeScheme()
        result = cube.regrid(mock.sentinel.TARGET, scheme)
        assert result == (scheme, cube, mock.sentinel.TARGET, cube)


class Test_copy:
    def _check_copy(self, cube, cube_copy):
        assert cube_copy is not cube
        assert cube_copy == cube
        assert cube_copy.core_data() is not cube.core_data()
        if ma.isMaskedArray(cube.data):
            _shared_utils.assert_masked_array_equal(cube_copy.data, cube.data)
            if cube.data.mask is not ma.nomask:
                # "No mask" is a constant : all other cases must be distinct.
                assert cube_copy.core_data().mask is not cube.core_data().mask
        else:
            _shared_utils.assert_array_equal(cube_copy.data, cube.data)

    def test(self):
        cube = stock.simple_3d()
        self._check_copy(cube, cube.copy())

    def test_copy_ancillary_variables(self):
        cube = stock.simple_3d()
        avr = AncillaryVariable([2, 3], long_name="foo")
        cube.add_ancillary_variable(avr, 0)
        self._check_copy(cube, cube.copy())

    def test_copy_cell_measures(self):
        cube = stock.simple_3d()
        cms = CellMeasure([2, 3], long_name="foo")
        cube.add_cell_measure(cms, 0)
        self._check_copy(cube, cube.copy())

    def test_copy_replace_data(self):
        cube = stock.simple_3d()
        new_data = np.ones(cube.shape)
        new_cube = cube.copy(data=new_data)
        assert new_cube.metadata == new_cube.metadata
        _shared_utils.assert_array_equal(new_cube.data, new_data)

    def test_copy_to_dataless(self):
        cube = stock.simple_3d()
        new_cube = cube.copy(iris.DATALESS)
        assert new_cube.metadata == cube.metadata
        assert new_cube.data is None
        assert new_cube.shape == cube.shape

    def test_copy_from_dataless(self):
        cube = stock.simple_3d()
        cube.data = None
        new_cube = cube.copy()
        assert new_cube.metadata == cube.metadata
        assert new_cube.data is cube.data
        assert new_cube.shape == cube.shape

    def test__masked_emptymask(self):
        cube = Cube(ma.array([0, 1]))
        self._check_copy(cube, cube.copy())

    def test__masked_arraymask(self):
        cube = Cube(ma.array([0, 1], mask=[True, False]))
        self._check_copy(cube, cube.copy())

    def test__scalar(self):
        cube = Cube(0)
        self._check_copy(cube, cube.copy())

    def test__masked_scalar_emptymask(self):
        cube = Cube(ma.array(0))
        self._check_copy(cube, cube.copy())

    def test__masked_scalar_arraymask(self):
        cube = Cube(ma.array(0, mask=False))
        self._check_copy(cube, cube.copy())

    def test__lazy(self):
        # 2022-11-02: Dask's current behaviour is that the computed array will
        #  be the same for cube and cube.copy(), even if the Dask arrays are
        #  different.
        cube = Cube(as_lazy_data(np.array([1, 0])))
        self._check_copy(cube, cube.copy())


def _add_test_meshcube(self, nomesh=False, n_z=2, **meshcoord_kwargs):
    """Common setup action : Create a standard mesh test cube with a variety of coords, and save the cube and various of
    its components as properties of the 'self' TestCase.

    """
    nomesh_faces = 5 if nomesh else None
    cube, parts = sample_mesh_cube(
        nomesh_faces=nomesh_faces, n_z=n_z, with_parts=True, **meshcoord_kwargs
    )
    mesh, zco, mesh_dimco, auxco_x, meshx, meshy = parts
    self.mesh = mesh
    self.dimco_z = zco
    self.dimco_mesh = mesh_dimco
    if not nomesh:
        self.meshco_x = meshx
        self.meshco_y = meshy
    self.auxco_x = auxco_x
    self.allcoords = [meshx, meshy, zco, mesh_dimco, auxco_x]
    self.cube = cube


class Test_coords__mesh_coords:
    """Checking *only* the new "mesh_coords" keyword of the coord/coords methods.

    This is *not* attached to the existing tests for this area, as they are
    very old and patchy legacy tests.  See: iris.tests.test_cdm.TestQueryCoord.

    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a standard test cube with a variety of types of coord.
        _add_test_meshcube(self)

    def _assert_lists_equal(self, items_a, items_b):
        """Check that two lists of coords, cubes etc contain the same things.
        Lists must contain the same items, including any repeats, but can be in
        a different order.

        """

        # Compare (and thus sort) by their *common* metadata.
        def sortkey(item):
            return BaseMetadata.from_metadata(item.metadata)

        items_a = sorted(items_a, key=sortkey)
        items_b = sorted(items_b, key=sortkey)
        assert items_a == items_b

    def test_coords__all__meshcoords_default(self):
        # coords() includes mesh-coords along with the others.
        result = self.cube.coords()
        expected = self.allcoords
        self._assert_lists_equal(expected, result)

    def test_coords__all__meshcoords_only(self):
        # Coords(mesh_coords=True) returns only mesh-coords.
        result = self.cube.coords(mesh_coords=True)
        expected = [self.meshco_x, self.meshco_y]
        self._assert_lists_equal(expected, result)

    def test_coords__all__meshcoords_omitted(self):
        # Coords(mesh_coords=False) omits the mesh-coords.
        result = self.cube.coords(mesh_coords=False)
        expected = set(self.allcoords) - set([self.meshco_x, self.meshco_y])
        self._assert_lists_equal(expected, result)

    def test_coords__axis__meshcoords(self):
        # Coord (singular) with axis + mesh_coords=True
        result = self.cube.coord(axis="x", mesh_coords=True)
        assert result is self.meshco_x

    def test_coords__dimcoords__meshcoords(self):
        # dim_coords and mesh_coords should be mutually exclusive.
        result = self.cube.coords(dim_coords=True, mesh_coords=True)
        assert result == []

    def test_coords__nodimcoords__meshcoords(self):
        # When mesh_coords=True, dim_coords=False should have no effect.
        result = self.cube.coords(dim_coords=False, mesh_coords=True)
        expected = [self.meshco_x, self.meshco_y]
        self._assert_lists_equal(expected, result)


class Test_mesh:
    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a standard test cube with a variety of types of coord.
        _add_test_meshcube(self)

    def test_mesh(self):
        result = self.cube.mesh
        assert result is self.mesh

    def test_no_mesh(self):
        # Replace standard _setup cube with a no-mesh version.
        _add_test_meshcube(self, nomesh=True)
        result = self.cube.mesh
        assert result is None

    def test_mesh_scalar_index(self):
        # Test correct scalar indexing of a mesh dimension.
        from iris.experimental.mesh_coord_indexing import SETTING, Options

        cube = self.cube
        mesh_dim = cube.mesh_dim()
        indexing = [slice(None)] * cube.ndim
        indexing[mesh_dim] = 0
        with SETTING.context(Options.MESH_INDEX_SET):
            result = cube[tuple(indexing)]
        assert result.mesh is not None
        assert result.mesh_dim() is None
        mesh_coords = result.coords(mesh_coords=True)
        for mesh_coord in mesh_coords:
            assert mesh_coord.shape == (1,)


class Test_location:
    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a standard test cube with a variety of types of coord.
        _add_test_meshcube(self)

    def test_no_mesh(self):
        # Replace standard _setup cube with a no-mesh version.
        _add_test_meshcube(self, nomesh=True)
        result = self.cube.location
        assert result is None

    def test_mesh(self):
        cube = self.cube
        result = cube.location
        assert result == self.meshco_x.location

    def test_alternate_location(self):
        # Replace standard _setup cube with an edge-based version.
        _add_test_meshcube(self, location="edge")
        cube = self.cube
        result = cube.location
        assert result == "edge"


class Test_mesh_dim:
    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a standard test cube with a variety of types of coord.
        _add_test_meshcube(self)

    def test_no_mesh(self):
        # Replace standard _setup cube with a no-mesh version.
        _add_test_meshcube(self, nomesh=True)
        result = self.cube.mesh_dim()
        assert result is None

    def test_mesh(self):
        cube = self.cube
        result = cube.mesh_dim()
        assert result == 1

    def test_alternate(self):
        # Replace standard _setup cube with an edge-based version.
        _add_test_meshcube(self, location="edge")
        cube = self.cube
        # Transpose the cube : the mesh dim is then 0
        cube.transpose()
        result = cube.mesh_dim()
        assert result == 0


class Test__init__mesh:
    """Test that creation with mesh-coords functions, and prevents a cube having
    incompatible mesh-coords.

    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a standard test mesh and other useful components.
        mesh = sample_mesh()
        meshco = sample_meshcoord(mesh=mesh)
        self.mesh = mesh
        self.meshco = meshco
        self.nz = 2
        self.n_faces = meshco.shape[0]

    def test_mesh(self):
        # Create a new cube from some of the parts.
        nz, n_faces = self.nz, self.n_faces
        dimco_z = DimCoord(np.arange(nz), long_name="z")
        dimco_mesh = DimCoord(np.arange(n_faces), long_name="x")
        meshco = self.meshco
        cube = Cube(
            np.zeros((nz, n_faces)),
            dim_coords_and_dims=[(dimco_z, 0), (dimco_mesh, 1)],
            aux_coords_and_dims=[(meshco, 1)],
        )
        assert cube.mesh == meshco.mesh

    def test_fail_dim_meshcoord(self):
        # As "test_mesh", but attempt to use the meshcoord as a dim-coord.
        # This should not be allowed.
        nz, n_faces = self.nz, self.n_faces
        dimco_z = DimCoord(np.arange(nz), long_name="z")
        meshco = self.meshco
        with pytest.raises(ValueError, match="may not be an AuxCoord"):
            Cube(
                np.zeros((nz, n_faces)),
                dim_coords_and_dims=[(dimco_z, 0), (meshco, 1)],
            )

    def test_multi_meshcoords(self):
        meshco_x = sample_meshcoord(axis="x", mesh=self.mesh)
        meshco_y = sample_meshcoord(axis="y", mesh=self.mesh)
        n_faces = meshco_x.shape[0]
        cube = Cube(
            np.zeros(n_faces),
            aux_coords_and_dims=[(meshco_x, 0), (meshco_y, 0)],
        )
        assert cube.mesh == meshco_x.mesh

    def test_fail_meshcoords_different_locations(self):
        # Same as successful 'multi_mesh', but different locations.
        # N.B. must have a mesh with n-faces == n-edges to test this
        mesh = sample_mesh(n_faces=7, n_edges=7)
        meshco_1 = sample_meshcoord(axis="x", mesh=mesh, location="face")
        meshco_2 = sample_meshcoord(axis="y", mesh=mesh, location="edge")
        # They should still have the same *shape* (or would fail anyway)
        assert meshco_1.shape == meshco_2.shape
        n_faces = meshco_1.shape[0]
        msg = "does not match existing cube location"
        with pytest.raises(ValueError, match=msg):
            Cube(
                np.zeros(n_faces),
                aux_coords_and_dims=[(meshco_1, 0), (meshco_2, 0)],
            )

    def test_meshcoords_equal_meshes(self):
        meshco_x = sample_meshcoord(axis="x")
        meshco_y = sample_meshcoord(axis="y")
        n_faces = meshco_x.shape[0]
        Cube(
            np.zeros(n_faces),
            aux_coords_and_dims=[(meshco_x, 0), (meshco_y, 0)],
        )

    def test_fail_meshcoords_different_meshes(self):
        meshco_x = sample_meshcoord(axis="x")
        meshco_y = sample_meshcoord(axis="y")  # Own (different) mesh
        meshco_y.mesh.long_name = "new_name"
        n_faces = meshco_x.shape[0]
        with pytest.raises(ValueError, match="MeshXY.* does not match"):
            Cube(
                np.zeros(n_faces),
                aux_coords_and_dims=[(meshco_x, 0), (meshco_y, 0)],
            )

    def test_fail_meshcoords_different_dims(self):
        # Same as 'test_mesh', but meshcoords on different dimensions.
        # Replace standard setup with one where n_z == n_faces.
        n_z, n_faces = 4, 4
        mesh = sample_mesh(n_faces=n_faces)
        meshco_x = sample_meshcoord(mesh=mesh, axis="x")
        meshco_y = sample_meshcoord(mesh=mesh, axis="y")
        msg = "does not match existing cube mesh dimension"
        with pytest.raises(ValueError, match=msg):
            Cube(
                np.zeros((n_z, n_faces)),
                aux_coords_and_dims=[(meshco_x, 1), (meshco_y, 0)],
            )


class Test__add_aux_coord__mesh:
    """Test that "Cube.add_aux_coord" functions with a mesh-coord, and prevents a
    cube having incompatible mesh-coords.

    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        _add_test_meshcube(self)
        # Remove the existing "meshco_y", so we can add similar ones without
        # needing to distinguish from the existing.
        self.cube.remove_coord(self.meshco_y)

    def test_add_compatible(self):
        cube = self.cube
        meshco_y = self.meshco_y
        # Add the y-meshco back into the cube.
        cube.add_aux_coord(meshco_y, 1)
        assert meshco_y in cube.coords(mesh_coords=True)

    def test_add_equal_mesh(self):
        # Make a duplicate y-meshco, and rename so it can add into the cube.
        cube = self.cube
        # Create 'meshco_y' duplicate, but a new mesh
        meshco_y = sample_meshcoord(axis="y")
        cube.add_aux_coord(meshco_y, 1)
        assert meshco_y in cube.coords(mesh_coords=True)

    def test_fail_different_mesh(self):
        # Make a duplicate y-meshco, and rename so it can add into the cube.
        cube = self.cube
        # Create 'meshco_y' duplicate, but a new mesh
        meshco_y = sample_meshcoord(axis="y")
        meshco_y.mesh.long_name = "new_name"
        msg = "does not match existing cube mesh"
        with pytest.raises(ValueError, match=msg):
            cube.add_aux_coord(meshco_y, 1)

    def test_fail_different_location(self):
        # Make a new mesh with equal n_faces and n_edges
        mesh = sample_mesh(n_faces=4, n_edges=4)
        # Re-make the test objects based on that.
        _add_test_meshcube(self, mesh=mesh)
        cube = self.cube
        cube.remove_coord(self.meshco_y)  # Remove y-coord, as in _setup()
        # Create a new meshco_y, same mesh but based on edges.
        meshco_y = sample_meshcoord(axis="y", mesh=self.mesh, location="edge")
        msg = "does not match existing cube location"
        with pytest.raises(ValueError, match=msg):
            cube.add_aux_coord(meshco_y, 1)

    def test_fail_different_dimension(self):
        # Re-make the test objects with the non-mesh dim equal in length.
        n_faces = self.cube.shape[1]
        _add_test_meshcube(self, n_z=n_faces)
        cube = self.cube
        meshco_y = self.meshco_y
        cube.remove_coord(meshco_y)  # Remove y-coord, as in _setup()

        # Attempt to re-attach the 'y' meshcoord, to a different cube dimension.
        msg = "does not match existing cube mesh dimension"
        with pytest.raises(ValueError, match=msg):
            cube.add_aux_coord(meshco_y, 0)


class Test__add_dim_coord__mesh:
    """Test that "Cube.add_dim_coord" cannot work with a mesh-coord."""

    def test(self):
        # Create a mesh with only 2 faces, so coord *can't* be non-monotonic.
        mesh = sample_mesh(n_faces=2)
        meshco = sample_meshcoord(mesh=mesh)
        cube = Cube([0, 1])
        with pytest.raises(ValueError, match="may not be an AuxCoord"):
            cube.add_dim_coord(meshco, 0)


class Test__eq__mesh:
    """Check that cubes with meshes support == as expected.

    Note: there is no special code for this in iris.cube.Cube : it is
    provided by the coord comparisons.

    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a 'standard' test cube.
        _add_test_meshcube(self)

    def test_copied_cube_match(self):
        cube = self.cube
        cube2 = cube.copy()
        assert cube == cube2

    def test_equal_mesh_match(self):
        cube1 = self.cube
        # re-create an identical cube, using the same mesh.
        _add_test_meshcube(self)
        cube2 = self.cube
        assert cube1 == cube2

    def test_new_mesh_different(self):
        cube1 = self.cube
        # re-create an identical cube, using a different mesh.
        _add_test_meshcube(self)
        self.cube.mesh.long_name = "new_name"
        cube2 = self.cube
        assert cube1 != cube2


class Test_dtype:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.dtypes = (
            np.dtype("int"),
            np.dtype("uint"),
            np.dtype("bool"),
            np.dtype("float"),
        )

    def test_real_data(self):
        for dtype in self.dtypes:
            data = np.array([0, 1], dtype=dtype)
            cube = Cube(data)
            assert cube.dtype == dtype

    def test_real_data_masked__mask_unset(self):
        for dtype in self.dtypes:
            data = ma.array([0, 1], dtype=dtype)
            cube = Cube(data)
            assert cube.dtype == dtype

    def test_real_data_masked__mask_set(self):
        for dtype in self.dtypes:
            data = ma.array([0, 1], dtype=dtype)
            data[0] = ma.masked
            cube = Cube(data)
            assert cube.dtype == dtype

    def test_lazy_data(self):
        for dtype in self.dtypes:
            data = np.array([0, 1], dtype=dtype)
            cube = Cube(as_lazy_data(data))
            assert cube.dtype == dtype
            # Check that accessing the dtype does not trigger loading
            # of the data.
            assert cube.has_lazy_data()

    def test_lazy_data_masked__mask_unset(self):
        for dtype in self.dtypes:
            data = ma.array([0, 1], dtype=dtype)
            cube = Cube(as_lazy_data(data))
            assert cube.dtype == dtype
            # Check that accessing the dtype does not trigger loading
            # of the data.
            assert cube.has_lazy_data()

    def test_lazy_data_masked__mask_set(self):
        for dtype in self.dtypes:
            data = ma.array([0, 1], dtype=dtype)
            data[0] = ma.masked
            cube = Cube(as_lazy_data(data))
            assert cube.dtype == dtype
            # Check that accessing the dtype does not trigger loading
            # of the data.
            assert cube.has_lazy_data()


class TestSubset:
    @pytest.mark.parametrize(
        ("data", "shape"), [(0, None), (None, ())], ids=["with_data", "dataless"]
    )
    def test_scalar_coordinate(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="apricot", units="1")
        cube.add_aux_coord(DimCoord([0], long_name="banana", units="1"))
        result = cube.subset(cube.coord("banana"))
        assert cube == result

    @pytest.mark.parametrize(
        ("data", "shape"),
        [(np.zeros(4), None), (None, (4,))],
        ids=["with_data", "dataless"],
    )
    def test_dimensional_coordinate(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="tinned_peach", units="1")
        cube.add_dim_coord(
            DimCoord([0, 1, 2, 3], long_name="sixteen_ton_weight", units="1"),
            0,
        )
        result = cube.subset(cube.coord("sixteen_ton_weight"))
        assert cube == result

    @pytest.mark.parametrize(
        ("data", "shape"), [(0, None), (None, ())], ids=["with_data", "dataless"]
    )
    def test_missing_coordinate(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="raspberry", units="1")
        cube.add_aux_coord(DimCoord([0], long_name="loganberry", units="1"))
        bad_coord = DimCoord([0], long_name="tiger", units="1")
        pytest.raises(CoordinateNotFoundError, cube.subset, bad_coord)

    @pytest.mark.parametrize(
        ("data", "shape"), [(0, None), (None, ())], ids=["with_data", "dataless"]
    )
    def test_different_coordinate(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="raspberry", units="1")
        cube.add_aux_coord(DimCoord([0], long_name="loganberry", units="1"))
        different_coord = DimCoord([2], long_name="loganberry", units="1")
        result = cube.subset(different_coord)
        assert result is None

    @pytest.mark.parametrize(
        ("data", "shape"), [([0, 1], None), (None, (2,))], ids=["with_data", "dataless"]
    )
    def test_different_coordinate_vector(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="raspberry", units="1")
        cube.add_dim_coord(DimCoord([0, 1], long_name="loganberry", units="1"), 0)
        different_coord = DimCoord([2], long_name="loganberry", units="1")
        result = cube.subset(different_coord)
        assert result is None

    @pytest.mark.parametrize(
        ("data", "shape"), [(0, None), (None, ())], ids=["with_data", "dataless"]
    )
    def test_not_coordinate(self, data, shape):
        cube = Cube(data=data, shape=shape, long_name="peach", units="1")
        cube.add_aux_coord(DimCoord([0], long_name="crocodile", units="1"))
        pytest.raises(ValueError, cube.subset, "Pointed Stick")


class Test_add_metadata:
    def test_add_dim_coord(self):
        cube = Cube(np.arange(3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 0)
        assert cube.coord("x") == x_coord

    def test_add_aux_coord(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="x")
        cube.add_aux_coord(x_coord, [0, 1])
        assert cube.coord("x") == x_coord

    def test_add_cell_measure(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        a_cell_measure = CellMeasure(np.arange(6).reshape(2, 3), long_name="area")
        cube.add_cell_measure(a_cell_measure, [0, 1])
        assert cube.cell_measure("area") == a_cell_measure

    def test_add_ancillary_variable(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        ancillary_variable = AncillaryVariable(
            data=np.arange(6).reshape(2, 3), long_name="detection quality"
        )
        cube.add_ancillary_variable(ancillary_variable, [0, 1])
        assert cube.ancillary_variable("detection quality") == ancillary_variable

    def test_add_valid_aux_factory(self):
        cube = Cube(np.arange(8).reshape(2, 2, 2))
        delta = AuxCoord(points=[0, 1], long_name="delta", units="m")
        sigma = AuxCoord(points=[0, 1], long_name="sigma")
        orog = AuxCoord(np.arange(4).reshape(2, 2), units="m")
        cube.add_aux_coord(delta, 0)
        cube.add_aux_coord(sigma, 0)
        cube.add_aux_coord(orog, (1, 2))
        factory = HybridHeightFactory(delta=delta, sigma=sigma, orography=orog)
        assert cube.add_aux_factory(factory) is None

    def test_error_for_add_invalid_aux_factory(self):
        cube = Cube(np.arange(8).reshape(2, 2, 2), long_name="bar")
        delta = AuxCoord(points=[0, 1], long_name="delta", units="m")
        sigma = AuxCoord(points=[0, 1], long_name="sigma")
        orog = AuxCoord(np.arange(4).reshape(2, 2), units="m", long_name="foo")
        cube.add_aux_coord(delta, 0)
        cube.add_aux_coord(sigma, 0)
        # Note orography is not added to the cube here
        factory = HybridHeightFactory(delta=delta, sigma=sigma, orography=orog)
        expected_error = "foo coordinate for factory is not present on cube bar"
        with pytest.raises(ValueError, match=expected_error):
            cube.add_aux_factory(factory)


class Test_remove_metadata:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        z_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="z")
        cube.add_aux_coord(z_coord, [0, 1])
        a_cell_measure = CellMeasure(np.arange(6).reshape(2, 3), long_name="area")
        self.b_cell_measure = CellMeasure(
            np.arange(6).reshape(2, 3), long_name="other_area"
        )
        cube.add_cell_measure(a_cell_measure, [0, 1])
        cube.add_cell_measure(self.b_cell_measure, [0, 1])
        ancillary_variable = AncillaryVariable(
            data=np.arange(6).reshape(2, 3), long_name="Quality of Detection"
        )
        cube.add_ancillary_variable(ancillary_variable, [0, 1])
        self.cube = cube

    def test_remove_dim_coord(self):
        self.cube.remove_coord(self.cube.coord("x"))
        assert self.cube.coords("x") == []

    def test_remove_aux_coord(self):
        self.cube.remove_coord(self.cube.coord("z"))
        assert self.cube.coords("z") == []

    def test_remove_cell_measure(self):
        self.cube.remove_cell_measure(self.cube.cell_measure("area"))
        assert self.cube._cell_measures_and_dims == [(self.b_cell_measure, (0, 1))]

    def test_remove_cell_measure_by_name(self):
        self.cube.remove_cell_measure("area")
        assert self.cube._cell_measures_and_dims == [(self.b_cell_measure, (0, 1))]

    def test_fail_remove_cell_measure_by_name(self):
        with pytest.raises(CellMeasureNotFoundError):
            self.cube.remove_cell_measure("notarea")

    def test_remove_ancilliary_variable(self):
        self.cube.remove_ancillary_variable(
            self.cube.ancillary_variable("Quality of Detection")
        )
        assert self.cube._ancillary_variables_and_dims == []

    def test_remove_ancilliary_variable_by_name(self):
        self.cube.remove_ancillary_variable("Quality of Detection")
        assert self.cube._ancillary_variables_and_dims == []

    def test_fail_remove_ancilliary_variable_by_name(self):
        with pytest.raises(AncillaryVariableNotFoundError):
            self.cube.remove_ancillary_variable("notname")


class TestCoords:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        self.x_coord = x_coord
        self.cube = cube

    def test_bad_coord(self):
        bad_coord = self.x_coord.copy()
        bad_coord.attributes = {"bad": "attribute"}
        re = (
            "Expected to find exactly 1 coordinate matching the given "
            "'x' coordinate's metadata, but found none."
        )
        with pytest.raises(CoordinateNotFoundError, match=re):
            _ = self.cube.coord(bad_coord)


class Test_coord_division_units:
    def test(self):
        aux = AuxCoord(1, long_name="length", units="metres")
        cube = Cube(1, units="seconds")
        assert (aux / cube).units == "m.s-1"


class Test__getitem_DimCoord:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        x_coord_aux = DimCoord(points=np.array([2, 3, 4]), long_name="x_aux")
        cube.add_aux_coord(x_coord_aux, 1)
        y_coord = DimCoord(points=np.array([5, 6]), long_name="y")
        cube.add_dim_coord(y_coord, 0)
        z_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="z")
        cube.add_aux_coord(z_coord, [0, 1])
        self.cube = cube

    def test_dim_coords_2d(self):
        result = self.cube[0:2, 0:2]
        assert len(result.dim_coords) == 2
        for ix, size in enumerate(result.shape):
            assert result.coord(dim_coords=True, dimensions=ix).shape == (size,)
        assert result.coord("x_aux").shape == (result.shape[0],)

    def test_dim_coord_1d(self):
        result = self.cube[0, 0:2]
        assert len(result.dim_coords) == 1
        assert result.dim_coords[0].shape == result.shape
        assert result.coord("x_aux").shape == (result.shape[0],)

    def test_demote(self):
        result = self.cube[:, [0, 2, 1]]
        assert len(result.dim_coords) == 1
        assert result.coords(dimensions=1, dim_coords=True) == []


class Test__getitem_CellMeasure:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        y_coord = DimCoord(points=np.array([5, 6]), long_name="y")
        cube.add_dim_coord(y_coord, 0)
        z_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="z")
        cube.add_aux_coord(z_coord, [0, 1])
        a_cell_measure = CellMeasure(np.arange(6).reshape(2, 3), long_name="area")
        cube.add_cell_measure(a_cell_measure, [0, 1])
        self.cube = cube

    def test_cell_measure_2d(self):
        result = self.cube[0:2, 0:2]
        assert len(result.cell_measures()) == 1
        assert result.shape == result.cell_measures()[0].data.shape

    def test_cell_measure_1d(self):
        result = self.cube[0, 0:2]
        assert len(result.cell_measures()) == 1
        assert result.shape == result.cell_measures()[0].data.shape


class Test__getitem_AncillaryVariables:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        y_coord = DimCoord(points=np.array([5, 6]), long_name="y")
        cube.add_dim_coord(y_coord, 0)
        z_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="z")
        cube.add_aux_coord(z_coord, [0, 1])
        a_ancillary_variable = AncillaryVariable(
            data=np.arange(6).reshape(2, 3), long_name="foo"
        )
        cube.add_ancillary_variable(a_ancillary_variable, [0, 1])
        self.cube = cube

    def test_ancillary_variables_2d(self):
        result = self.cube[0:2, 0:2]
        assert len(result.ancillary_variables()) == 1
        assert result.shape == result.ancillary_variables()[0].data.shape

    def test_ancillary_variables_1d(self):
        result = self.cube[0, 0:2]
        assert len(result.ancillary_variables()) == 1
        assert result.shape == result.ancillary_variables()[0].data.shape


class TestAncillaryVariables:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(10 * np.arange(6).reshape(2, 3))
        self.ancill_var = AncillaryVariable(
            np.arange(6).reshape(2, 3),
            standard_name="number_of_observations",
            units="1",
        )
        cube.add_ancillary_variable(self.ancill_var, [0, 1])
        self.cube = cube

    def test_get_ancillary_variable(self):
        ancill_var = self.cube.ancillary_variable("number_of_observations")
        assert ancill_var == self.ancill_var

    def test_get_ancillary_variables(self):
        ancill_vars = self.cube.ancillary_variables("number_of_observations")
        assert len(ancill_vars) == 1
        assert ancill_vars[0] == self.ancill_var

    def test_get_ancillary_variable_obj(self):
        ancill_vars = self.cube.ancillary_variables(self.ancill_var)
        assert len(ancill_vars) == 1
        assert ancill_vars[0] == self.ancill_var

    def test_fail_get_ancillary_variables(self):
        with pytest.raises(AncillaryVariableNotFoundError):
            self.cube.ancillary_variable("other_ancill_var")

    def test_fail_get_ancillary_variables_obj(self):
        ancillary_variable = self.ancill_var.copy()
        ancillary_variable.long_name = "Number of observations at site"
        with pytest.raises(AncillaryVariableNotFoundError):
            self.cube.ancillary_variable(ancillary_variable)

    def test_ancillary_variable_dims(self):
        ancill_var_dims = self.cube.ancillary_variable_dims(self.ancill_var)
        assert ancill_var_dims == (0, 1)

    def test_fail_ancill_variable_dims(self):
        ancillary_variable = self.ancill_var.copy()
        ancillary_variable.long_name = "Number of observations at site"
        with pytest.raises(AncillaryVariableNotFoundError):
            self.cube.ancillary_variable_dims(ancillary_variable)

    def test_ancillary_variable_dims_by_name(self):
        ancill_var_dims = self.cube.ancillary_variable_dims("number_of_observations")
        assert ancill_var_dims == (0, 1)

    def test_fail_ancillary_variable_dims_by_name(self):
        with pytest.raises(AncillaryVariableNotFoundError):
            self.cube.ancillary_variable_dims("notname")


class TestCellMeasures:
    @pytest.fixture(autouse=True)
    def _setup(self):
        cube = Cube(np.arange(6).reshape(2, 3))
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        cube.add_dim_coord(x_coord, 1)
        z_coord = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="z")
        cube.add_aux_coord(z_coord, [0, 1])
        self.a_cell_measure = CellMeasure(
            np.arange(6).reshape(2, 3), long_name="area", units="m2"
        )
        cube.add_cell_measure(self.a_cell_measure, [0, 1])
        self.cube = cube

    def test_get_cell_measure(self):
        cm = self.cube.cell_measure("area")
        assert cm == self.a_cell_measure

    def test_get_cell_measures(self):
        cms = self.cube.cell_measures()
        assert len(cms) == 1
        assert cms[0] == self.a_cell_measure

    def test_get_cell_measures_obj(self):
        cms = self.cube.cell_measures(self.a_cell_measure)
        assert len(cms) == 1
        assert cms[0] == self.a_cell_measure

    def test_fail_get_cell_measure(self):
        with pytest.raises(CellMeasureNotFoundError):
            _ = self.cube.cell_measure("notarea")

    def test_fail_get_cell_measures_obj(self):
        a_cell_measure = self.a_cell_measure.copy()
        a_cell_measure.units = "km2"
        with pytest.raises(CellMeasureNotFoundError):
            _ = self.cube.cell_measure(a_cell_measure)

    def test_cell_measure_dims(self):
        cm_dims = self.cube.cell_measure_dims(self.a_cell_measure)
        assert cm_dims == (0, 1)

    def test_fail_cell_measure_dims(self):
        a_cell_measure = self.a_cell_measure.copy()
        a_cell_measure.units = "km2"
        with pytest.raises(CellMeasureNotFoundError):
            _ = self.cube.cell_measure_dims(a_cell_measure)

    def test_cell_measure_dims_by_name(self):
        cm_dims = self.cube.cell_measure_dims("area")
        assert cm_dims == (0, 1)

    def test_fail_cell_measure_dims_by_name(self):
        with pytest.raises(CellMeasureNotFoundError):
            self.cube.cell_measure_dims("notname")


class TestComponents:
    @pytest.fixture(autouse=True)
    def _setup(self):
        # A bare cube with just data and nothing else:
        self.bare_cube = Cube(np.arange(6).reshape(3, 2))

        # A cube with data and coords, cell measure and ancillary variable:
        self.cube = Cube(np.arange(6).reshape(3, 2))

        self.x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        self.cube.add_dim_coord(self.x_coord, 0)
        self.y_coord = DimCoord(points=np.array([2, 3]), long_name="y")
        self.cube.add_dim_coord(self.y_coord, 1)

        self.forecast_period = AuxCoord([6], standard_name="forecast_period")
        self.cube.add_aux_coord(self.forecast_period, None)

        self.a_cell_measure = CellMeasure(
            np.arange(6).reshape(3, 2), long_name="area", units="m2"
        )
        self.cube.add_cell_measure(self.a_cell_measure, [0, 1])

        self.ancill_var = AncillaryVariable(
            np.arange(6).reshape(3, 2),
            standard_name="number_of_observations",
            units="1",
        )
        self.cube.add_ancillary_variable(self.ancill_var, [0, 1])

        self.components = {
            "x": self.x_coord,
            "y": self.y_coord,
            "area": self.a_cell_measure,
            "number_of_observations": self.ancill_var,
            "forecast_period": self.forecast_period,
        }

        self.expected_dims = {
            "x": (0,),
            "y": (1,),
            "area": (0, 1),
            "number_of_observations": (0, 1),
            "forecast_period": (),
        }

    @pytest.fixture(params=["x", "y", "area", "number_of_observations"])
    def component_name(self, request):
        return request.param

    def test_components(self):
        components = self.cube.components()
        assert len(components) == len(self.components)
        for component in self.components.values():
            assert component in components

    def test_get_components_by_name(self, component_name):
        components = self.cube.components(component_name)
        assert len(components) == 1
        assert components[0] == self.components[component_name]

    def test_get_components_by_object(self, component_name):
        component_obj = self.components[component_name]
        components = self.cube.components(component_obj)
        assert len(components) == 1
        assert components[0] == component_obj

    def test_get_component_by_name(self, component_name):
        component = self.cube.component(component_name)
        assert component == self.components[component_name]

    def test_get_component_by_object(self, component_name):
        component_obj = self.components[component_name]
        component = self.cube.component(component_obj)
        assert component == component_obj

    def test_get_components_by_unknown_name(self):
        assert self.cube.components("bad_name") == []

    def test_get_components_by_unknown_object(self):
        bad_obj = DimCoord(points=np.array([0, 1]), long_name="bad_coord")
        assert self.cube.components(bad_obj) == []

    def test_fail_get_component_by_unknown_name(self):
        with pytest.raises(
            CubeComponentNotFoundError,
            match="Expected to find exactly 1 cube component",
        ):
            _ = self.cube.component("bad_name")

    def test_fail_get_component_by_unknown_object(self):
        bad_obj = DimCoord(points=np.array([0, 1]), long_name="bad_coord")
        with pytest.raises(
            CubeComponentNotFoundError,
            match="Expected to find exactly 1 cube component",
        ):
            _ = self.cube.component(bad_obj)

    def test_add_component_dim_x_coord(self):
        cube = Cube(np.arange(6).reshape(3, 2))
        component = self.components["x"]
        cube.add_component(component, 0)
        coord = cube.coord("x")
        assert coord == component
        assert cube._dim_coords_and_dims == [(component, 0)]

    def test_add_component_dim_y_coord(self):
        component = self.components["y"]
        self.bare_cube.add_component(component, 1)
        coord = self.bare_cube.coord("y")
        assert coord == component
        assert self.bare_cube._dim_coords_and_dims == [(component, 1)]

    def test_add_component_dim_coord_as_aux(self):
        # Try and add a dim coord to a dimension that already
        # has a dim coord. Should add as aux coord instead.
        component = self.components["x"].copy()
        component.long_name = "latitude"
        self.cube.add_component(component, 0)
        coord = self.cube.coord("latitude")
        assert coord == component
        assert coord not in self.cube.coords(dim_coords=True)

    def test_add_scalar_coord(self):
        scalar = AuxCoord(42, long_name="scalar_coord", units="1")
        self.bare_cube.add_component(scalar)
        coord = self.bare_cube.coord("scalar_coord")
        assert coord == scalar
        assert coord.cube_dims(self.bare_cube) == ()

    def test_fail_add_coord_bad_dims(self):
        coord = self.components["x"]
        with pytest.raises(CannotAddError, match="Unequal lengths"):
            self.bare_cube.add_component(coord, 1)

    def test_add_aux_coord(self):
        latitudes = AuxCoord([10, 20], long_name="latitude")
        self.cube.add_component(latitudes, 1)
        coord = self.cube.coord("latitude")
        assert coord == latitudes
        assert coord not in self.cube.coords(dim_coords=True)

    def test_add_ancillary_variable(self):
        component = self.components["number_of_observations"]
        self.bare_cube.add_component(component, (0, 1))
        ancill_var = self.bare_cube.ancillary_variable("number_of_observations")
        assert ancill_var == component

    def test_add_cell_measure(self):
        component = self.components["area"]
        self.bare_cube.add_component(component, (0, 1))
        cell_measure = self.bare_cube.cell_measure("area")
        assert cell_measure == component

    def test_fail_add_component_same_name(self, component_name):
        component = self.components[component_name]
        with pytest.raises(CannotAddError, match=r"Duplicate .* not permitted"):
            self.cube.add_component(component, 0)

    def test_fail_add_unknown_component(self):
        bad_component = int(1)
        with pytest.raises(CannotAddError, match="Cannot add component of type"):
            self.cube.add_component(bad_component)

    def test_remove_component_by_name(self, component_name):
        self.cube.remove_component(component_name)
        assert component_name not in [comp.name() for comp in self.cube.components()]

    def test_remove_component_by_object(self, component_name):
        component = self.components[component_name]
        self.cube.remove_component(component)
        assert component_name not in self.cube.components()

    def test_fail_remove_component_unknown_name(self):
        with pytest.raises(
            CubeComponentNotFoundError,
            match="Expected to find exactly 1 cube component",
        ):
            self.cube.remove_component("bad_name")

    def test_fail_remove_component_unknown_object(self):
        coord = self.components["x"].copy()
        coord.long_name = "bad_coord"
        with pytest.raises(CubeComponentNotFoundError):
            self.cube.remove_component(coord)

    def test_get_component_dims(self, component_name):
        dims = self.cube.component_dims(component_name)
        assert dims == self.expected_dims[component_name]


class Test_transpose:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.data = np.arange(24).reshape(3, 2, 4)
        self.cube = Cube(self.data)
        self.lazy_cube = Cube(as_lazy_data(self.data))

    def test_lazy_data(self):
        cube = self.lazy_cube
        cube.transpose()
        assert cube.has_lazy_data()
        _shared_utils.assert_array_equal(self.data.T, cube.data)

    def test_real_data(self):
        self.cube.transpose()
        assert not self.cube.has_lazy_data()
        assert self.data.base is self.cube.data.base
        _shared_utils.assert_array_equal(self.data.T, self.cube.data)

    def test_real_data__new_order(self):
        new_order = [2, 0, 1]
        self.cube.transpose(new_order)
        assert not self.cube.has_lazy_data()
        assert self.data.base is self.cube.data.base
        _shared_utils.assert_array_equal(self.data.transpose(new_order), self.cube.data)

    def test_lazy_data__new_order(self):
        new_order = [2, 0, 1]
        cube = self.lazy_cube
        cube.transpose(new_order)
        assert cube.has_lazy_data()
        _shared_utils.assert_array_equal(self.data.transpose(new_order), cube.data)

    def test_lazy_data__transpose_order_ndarray(self):
        # Check that a transpose order supplied as an array does not trip up
        # a dask transpose operation.
        new_order = np.array([2, 0, 1])
        cube = self.lazy_cube
        cube.transpose(new_order)
        assert cube.has_lazy_data()
        _shared_utils.assert_array_equal(self.data.transpose(new_order), cube.data)

    def test_bad_transpose_order(self):
        exp_emsg = "Incorrect number of dimensions"
        with pytest.raises(ValueError, match=exp_emsg):
            self.cube.transpose([1])

    def test_dim_coords(self):
        x_coord = DimCoord(points=np.array([2, 3, 4]), long_name="x")
        self.cube.add_dim_coord(x_coord, 0)
        self.cube.transpose()
        assert self.cube._dim_coords_and_dims == [(x_coord, 2)]

    def test_aux_coords(self):
        x_coord = AuxCoord(points=np.array([[2, 3], [8, 4], [7, 9]]), long_name="x")
        self.cube.add_aux_coord(x_coord, (0, 1))
        self.cube.transpose()
        assert self.cube._aux_coords_and_dims == [(x_coord, (2, 1))]

    def test_cell_measures(self):
        area_cm = CellMeasure(np.arange(12).reshape(3, 4), long_name="area of cells")
        self.cube.add_cell_measure(area_cm, (0, 2))
        self.cube.transpose()
        assert self.cube._cell_measures_and_dims == [(area_cm, (2, 0))]

    def test_ancillary_variables(self):
        ancill_var = AncillaryVariable(
            data=np.arange(8).reshape(2, 4), long_name="instrument error"
        )
        self.cube.add_ancillary_variable(ancill_var, (1, 2))
        self.cube.transpose()
        assert self.cube._ancillary_variables_and_dims == [(ancill_var, (1, 0))]


class Test_convert_units:
    def test_convert_unknown_units(self):
        cube = iris.cube.Cube(1)
        emsg = (
            "Cannot convert from unknown units. "
            'The "cube.units" attribute may be set directly.'
        )
        with pytest.raises(UnitConversionError, match=emsg):
            cube.convert_units("mm day-1")

    def test_preserves_lazy(self):
        real_data = np.arange(12.0).reshape((3, 4))
        lazy_data = as_lazy_data(real_data)
        cube = iris.cube.Cube(lazy_data, units="m")
        real_data_ft = Unit("m").convert(real_data, "ft")
        cube.convert_units("ft")
        assert cube.has_lazy_data()
        _shared_utils.assert_array_all_close(cube.data, real_data_ft)

    def test_dataless_convert(self):
        cube = iris.cube.Cube(shape=(3, 4), units="m")
        assert cube.units == "m"

        cube.convert_units("ft")
        assert cube.units == "ft"

    def test_unit_multiply(self):
        _client = Client()
        cube = iris.cube.Cube(da.arange(1), units="m")
        cube.units *= "s-1"
        cube.convert_units("m s-1")
        cube.data
        _client.close()

    @pytest.mark.parametrize(
        "attribute",
        [
            "valid_min",
            "valid_max",
            "valid_range",
            "actual_range",
        ],
    )
    def test_convert_attributes(self, attribute):
        cube = iris.cube.Cube(1, units="degrees_C")
        value = np.array([0, 10]) if attribute.endswith("range") else 0
        cube.attributes.locals[attribute] = value
        cube.convert_units("K")
        converted_value = Unit("degrees_C").convert(value, "K")
        _shared_utils.assert_array_all_close(
            cube.attributes.locals[attribute], converted_value
        )


class Test__eq__data:
    """Partial cube equality testing, for data type only."""

    def test_cube_identical_to_itself(self):
        cube = Cube([1.0])
        assert cube == cube

    def test_data_float_eq(self):
        cube1 = Cube([1.0])
        cube2 = Cube([1.0])
        assert cube1 == cube2

    def test_data_float_nan_eq(self):
        cube1 = Cube([np.nan, 1.0])
        cube2 = Cube([np.nan, 1.0])
        assert cube1 == cube2

    def test_data_float_eqtol(self):
        val1 = np.array(1.0, dtype=np.float32)
        # NOTE: Since v2.3, Iris uses "allclose".  Prior to that we used
        # "rtol=1e-8", and this example would *fail*.
        val2 = np.array(1.0 + 1.0e-6, dtype=np.float32)
        cube1 = Cube([val1])
        cube2 = Cube([val2])
        assert val1 != val2
        assert cube1 == cube2

    def test_data_float_not_eq(self):
        val1 = 1.0
        val2 = 1.0 + 1.0e-4
        cube1 = Cube([1.0, val1])
        cube2 = Cube([1.0, val2])
        assert cube1 != cube2

    def test_data_int_eq(self):
        cube1 = Cube([1, 2, 3])
        cube2 = Cube([1, 2, 3])
        assert cube1 == cube2

    def test_data_int_not_eq(self):
        cube1 = Cube([1, 2, 3])
        cube2 = Cube([1, 2, 0])
        assert cube1 != cube2

    # NOTE: since numpy v1.18, boolean array subtract is deprecated.
    def test_data_bool_eq(self):
        cube1 = Cube([True, False])
        cube2 = Cube([True, False])
        assert cube1 == cube2

    def test_data_bool_not_eq(self):
        cube1 = Cube([True, False])
        cube2 = Cube([True, True])
        assert cube1 != cube2

    def test_data_string_eq(self):
        cube1 = Cube(["a", "b", "c"])
        cube2 = Cube(["a", "b", "c"])
        assert cube1 == cube2

    def test_data_string_not_eq(self):
        cube1 = Cube(["a", "b", "c"])
        cube2 = Cube(["a", "b", "d"])
        assert cube1 != cube2


class Test__eq__meta:
    def test_ancillary_fail(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        avr = AncillaryVariable([2, 3], long_name="foo")
        cube2.add_ancillary_variable(avr, 0)
        assert cube1 != cube2

    def test_ancillary_reorder(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        avr1 = AncillaryVariable([2, 3], long_name="foo")
        avr2 = AncillaryVariable([4, 5], long_name="bar")
        # Add the same ancillary variables to cube1 and cube2 in
        # opposite orders.
        cube1.add_ancillary_variable(avr1, 0)
        cube1.add_ancillary_variable(avr2, 0)
        cube2.add_ancillary_variable(avr2, 0)
        cube2.add_ancillary_variable(avr1, 0)
        assert cube1 == cube2

    def test_ancillary_diff_data(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        avr1 = AncillaryVariable([2, 3], long_name="foo")
        avr2 = AncillaryVariable([4, 5], long_name="foo")
        cube1.add_ancillary_variable(avr1, 0)
        cube2.add_ancillary_variable(avr2, 0)
        assert cube1 != cube2

    def test_cell_measure_fail(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cms = CellMeasure([2, 3], long_name="foo")
        cube2.add_cell_measure(cms, 0)
        assert cube1 != cube2

    def test_cell_measure_reorder(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cms1 = CellMeasure([2, 3], long_name="foo")
        cms2 = CellMeasure([4, 5], long_name="bar")
        # Add the same cell measure to cube1 and cube2 in
        # opposite orders.
        cube1.add_cell_measure(cms1, 0)
        cube1.add_cell_measure(cms2, 0)
        cube2.add_cell_measure(cms2, 0)
        cube2.add_cell_measure(cms1, 0)
        assert cube1 == cube2

    def test_cell_measure_diff_data(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cms1 = CellMeasure([2, 3], long_name="foo")
        cms2 = CellMeasure([4, 5], long_name="foo")
        cube1.add_cell_measure(cms1, 0)
        cube2.add_cell_measure(cms2, 0)
        assert cube1 != cube2

    def test_cell_method_fail(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cmth = CellMethod("mean", "time", "6hr")
        cube2.add_cell_method(cmth)
        assert cube1 != cube2

    # Unlike cell measures, cell methods are order sensitive.
    def test_cell_method_reorder_fail(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cmth1 = CellMethod("mean", "time", "6hr")
        cmth2 = CellMethod("mean", "time", "12hr")
        # Add the same cell method to cube1 and cube2 in
        # opposite orders.
        cube1.add_cell_method(cmth1)
        cube1.add_cell_method(cmth2)
        cube2.add_cell_method(cmth2)
        cube2.add_cell_method(cmth1)
        assert cube1 != cube2

    def test_cell_method_correct_order(self):
        cube1 = Cube([0, 1])
        cube2 = Cube([0, 1])
        cmth1 = CellMethod("mean", "time", "6hr")
        cmth2 = CellMethod("mean", "time", "12hr")
        # Add the same cell method to cube1 and cube2 in
        # the same order.
        cube1.add_cell_method(cmth1)
        cube1.add_cell_method(cmth2)
        cube2.add_cell_method(cmth1)
        cube2.add_cell_method(cmth2)
        assert cube1 == cube2


@pytest.fixture
def simplecube():
    return stock.simple_2d_w_cell_measure_ancil_var()


class Test__dimensional_metadata:
    """Tests for the "Cube._dimensional_data" method.

    NOTE: test could all be static methods, but that adds a line to each definition.
    """

    def test_not_found(self, simplecube):
        with pytest.raises(KeyError, match="was not found in"):
            simplecube._dimensional_metadata("grid_latitude")

    def test_dim_coord_name_found(self, simplecube):
        res = simplecube._dimensional_metadata("bar")
        assert res == simplecube.coord("bar")

    def test_dim_coord_instance_found(self, simplecube):
        res = simplecube._dimensional_metadata(simplecube.coord("bar"))
        assert res == simplecube.coord("bar")

    def test_aux_coord_name_found(self, simplecube):
        res = simplecube._dimensional_metadata("wibble")
        assert res == simplecube.coord("wibble")

    def test_aux_coord_instance_found(self, simplecube):
        res = simplecube._dimensional_metadata(simplecube.coord("wibble"))
        assert res == simplecube.coord("wibble")

    def test_cell_measure_name_found(self, simplecube):
        res = simplecube._dimensional_metadata("cell_area")
        assert res == simplecube.cell_measure("cell_area")

    def test_cell_measure_instance_found(self, simplecube):
        res = simplecube._dimensional_metadata(simplecube.cell_measure("cell_area"))
        assert res == simplecube.cell_measure("cell_area")

    def test_ancillary_var_name_found(self, simplecube):
        res = simplecube._dimensional_metadata("quality_flag")
        assert res == simplecube.ancillary_variable("quality_flag")

    def test_ancillary_var_instance_found(self, simplecube):
        res = simplecube._dimensional_metadata(
            simplecube.ancillary_variable("quality_flag")
        )
        assert res == simplecube.ancillary_variable("quality_flag")

    def test_two_with_same_name(self, simplecube):
        # If a cube has two _DimensionalMetadata objects with the same name, the
        # current behaviour results in _dimensional_metadata returning the first
        # one it finds.
        simplecube.cell_measure("cell_area").rename("wibble")
        res = simplecube._dimensional_metadata("wibble")
        assert res == simplecube.coord("wibble")

    def test_two_with_same_name_specify_instance(self, simplecube):
        # The cube has two _DimensionalMetadata objects with the same name so
        # we specify the _DimensionalMetadata instance to ensure it returns the
        # correct one.
        simplecube.cell_measure("cell_area").rename("wibble")
        res = simplecube._dimensional_metadata(simplecube.cell_measure("wibble"))
        assert res == simplecube.cell_measure("wibble")


class TestReprs:
    """Confirm that str(cube), repr(cube) and cube.summary() work by creating a fresh
    :class:`iris._representation.cube_printout.CubePrinter` object, and using it
    in the expected ways.

    Notes
    -----
    This only tests code connectivity.  The functionality is tested elsewhere, in
    `iris.tests.unit._representation.cube_printout.test_CubePrintout`.
    """

    # Note: logically this could be a staticmethod, but that seems to upset Pytest
    @pytest.fixture
    def patched_cubeprinter(self, mocker):
        target = "iris._representation.cube_printout.CubePrinter"
        instance_mock = mock.MagicMock(
            to_string=mock.MagicMock(return_value="")  # NB this must return a string
        )
        class_mock = mocker.patch(target, return_value=instance_mock)
        return class_mock, instance_mock

    @staticmethod
    def _check_expected_effects(simplecube, patched_cubeprinter, oneline, padding):
        class_mock, instance_mock = patched_cubeprinter
        assert class_mock.call_args_list == [
            # "CubePrinter()" was called exactly once, with the cube as arg
            mock.call(simplecube)
        ]
        assert instance_mock.to_string.call_args_list == [
            # "CubePrinter(cube).to_string()" was called exactly once, with these args
            mock.call(oneline=oneline, name_padding=padding)
        ]

    def test_str_effects(self, simplecube, patched_cubeprinter):
        str(simplecube)
        self._check_expected_effects(
            simplecube, patched_cubeprinter, oneline=False, padding=35
        )

    def test_repr_effects(self, simplecube, patched_cubeprinter):
        repr(simplecube)
        self._check_expected_effects(
            simplecube, patched_cubeprinter, oneline=True, padding=1
        )

    def test_summary_effects(self, simplecube, patched_cubeprinter):
        simplecube.summary(
            shorten=mock.sentinel.oneliner, name_padding=mock.sentinel.padding
        )
        self._check_expected_effects(
            simplecube,
            patched_cubeprinter,
            oneline=mock.sentinel.oneliner,
            padding=mock.sentinel.padding,
        )


class TestHtmlRepr:
    """Confirm that Cube._repr_html_() creates a fresh
    :class:`iris.experimental.representation.CubeRepresentation` object, and uses it
    in the expected way.

    Notes
    -----
    This only tests code connectivity.  The functionality is tested elsewhere, in
    `iris.tests.unit.experimental.representation.test_CubeRepresentation`.
    """

    # Note: logically this could be a staticmethod, but that seems to upset Pytest
    @pytest.fixture
    def patched_cubehtml(self, mocker):
        target = "iris.experimental.representation.CubeRepresentation"
        instance_mock = mock.MagicMock(
            repr_html=mock.MagicMock(return_value="")  # NB this must return a string
        )
        class_mock = mocker.patch(target, return_value=instance_mock)
        return class_mock, instance_mock

    @staticmethod
    def test__repr_html__effects(simplecube, patched_cubehtml):
        simplecube._repr_html_()

        class_mock, instance_mock = patched_cubehtml
        assert class_mock.call_args_list == [
            # "CubeRepresentation()" was called exactly once, with the cube as arg
            mock.call(simplecube)
        ]
        assert instance_mock.repr_html.call_args_list == [
            # "CubeRepresentation(cube).repr_html()" was called exactly once, with no args
            mock.call()
        ]


class Test__cell_methods:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.cube = Cube([0])
        self.cm = CellMethod("mean", "time", "6hr")
        self.cm2 = CellMethod("max", "latitude", "4hr")

    def test_none(self):
        assert self.cube.cell_methods == ()

    def test_one(self):
        cube = Cube([0], cell_methods=[self.cm])
        expected = (self.cm,)
        assert expected == cube.cell_methods

    def test_empty_assigns(self):
        testargs = [(), [], {}, 0, 0.0, False, None]
        results = []
        for arg in testargs:
            cube = self.cube.copy()
            cube.cell_methods = arg  # assign test object
            results.append(cube.cell_methods)  # capture what is read back
        expected_results = [()] * len(testargs)
        assert expected_results == results

    def test_single_assigns(self):
        cms = (self.cm, self.cm2)
        # Any type of iterable ought to work
        # But N.B. *not* testing sets, as order is not stable
        testargs = [cms, list(cms), {cm: 1 for cm in cms}]
        results = []
        for arg in testargs:
            cube = self.cube.copy()
            cube.cell_methods = arg  # assign test object
            results.append(cube.cell_methods)  # capture what is read back
        expected_results = [cms] * len(testargs)
        assert expected_results == results

    def test_fail_assign_noniterable(self):
        test_object = object()
        with pytest.raises(TypeError, match="not iterable"):
            self.cube.cell_methods = test_object

    def test_fail_create_noniterable(self):
        test_object = object()
        with pytest.raises(TypeError, match="not iterable"):
            Cube([0], cell_methods=test_object)

    def test_fail_assign_noncellmethod(self):
        test_object = object()
        with pytest.raises(ValueError, match="not an iris.coords.CellMethod"):
            self.cube.cell_methods = (test_object,)

    def test_fail_create_noncellmethod(self):
        test_object = object()
        with pytest.raises(ValueError, match="not an iris.coords.CellMethod"):
            Cube([0], cell_methods=[test_object])

    def test_assign_derivedcellmethod(self):
        class DerivedCellMethod(CellMethod):
            pass

        test_object = DerivedCellMethod("mean", "time", "6hr")
        cms = (test_object,)
        self.cube.cell_methods = (test_object,)
        assert cms == self.cube.cell_methods

    def test_fail_assign_duckcellmethod(self):
        # Can't currently assign a "duck-typed" CellMethod replacement, since
        # implementation requires class membership (boo!)
        DuckCellMethod = namedtuple("DuckCellMethod", CellMethod._names)
        test_object = DuckCellMethod(*CellMethod._names)  # fill props with value==name
        with pytest.raises(ValueError, match="not an iris.coords.CellMethod"):
            self.cube.cell_methods = (test_object,)


class TestAttributesProperty:
    def test_attrs_type(self):
        # Cube attributes are always of a special dictionary type.
        cube = Cube([0], attributes={"a": 1})
        assert type(cube.attributes) is CubeAttrsDict
        assert cube.attributes == {"a": 1}

    def test_attrs_remove(self):
        # Wiping attributes replaces the stored object
        cube = Cube([0], attributes={"a": 1})
        attrs = cube.attributes
        cube.attributes = None
        assert cube.attributes is not attrs
        assert type(cube.attributes) is CubeAttrsDict
        assert cube.attributes == {}

    def test_attrs_clear(self):
        # Clearing attributes leaves the same object
        cube = Cube([0], attributes={"a": 1})
        attrs = cube.attributes
        cube.attributes.clear()
        assert cube.attributes is attrs
        assert type(cube.attributes) is CubeAttrsDict
        assert cube.attributes == {}


class Test_is_dataless:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.data = np.array(0)
        self.shape = (0,)

    def test_with_data(self):
        cube = Cube(data=self.data)
        assert not cube.is_dataless()

    def test_without_data(self):
        cube = Cube(data=None, shape=self.shape)
        assert cube.is_dataless()


class Test_coord_dims:
    """Tests for :meth:`iris.cube.Cube.coord_dims`."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        # Build a 3D cube with dimension coordinates and auxiliary
        # coordinates spanning one and multiple dimensions.

        # Set-up the cube.
        data = np.arange(24).reshape(2, 3, 4)
        cube = Cube(data)

        # Set-up the DimCoords and add them to the cube.
        x_coord = DimCoord(points=np.array([0, 1]), long_name="x")
        y_coord = DimCoord(points=np.array([0, 1, 2]), long_name="y")
        z_coord = DimCoord(points=np.array([0, 1, 2, 3]), long_name="z")
        cube.add_dim_coord(x_coord, 0)
        cube.add_dim_coord(y_coord, 1)
        cube.add_dim_coord(z_coord, 2)

        # Set-up the AuxCoords and add them to the cube.
        aux_1d = AuxCoord(points=np.array([0, 1]), long_name="aux_1d")
        aux_2d = AuxCoord(points=np.arange(6).reshape(2, 3), long_name="aux_2d")
        cube.add_aux_coord(aux_1d, 0)
        cube.add_aux_coord(aux_2d, (0, 1))

        # Assign them all to class variables.
        self.cube = cube
        self.x_coord = x_coord
        self.aux_1d = aux_1d
        self.aux_2d = aux_2d

    def test_dim_coord(self):
        # A dimension coordinate is found by object identity.
        assert self.cube.coord_dims(self.x_coord) == (0,)

    def test_string_name(self):
        # A coordinate may be looked up by its string name.
        assert self.cube.coord_dims("y") == (1,)

    def test_aux_coord_single_dim(self):
        # An auxiliary coordinate spanning a single dimension.
        assert self.cube.coord_dims(self.aux_1d) == (0,)

    def test_aux_coord_multiple_dims(self):
        # An auxiliary coordinate spanning multiple dimensions.
        assert self.cube.coord_dims(self.aux_2d) == (0, 1)

    @pytest.fixture
    def aux_factory(self):
        # Dependencies for a hybrid-height derived coordinate ("altitude").
        delta = AuxCoord(points=np.array([0, 1]), long_name="delta", units="m")
        sigma = AuxCoord(points=np.array([0, 1]), long_name="sigma")
        orography = AuxCoord(
            np.arange(12).reshape(3, 4), units="m", long_name="orography"
        )
        self.cube.add_aux_coord(delta, 0)
        self.cube.add_aux_coord(sigma, 0)
        self.cube.add_aux_coord(orography, (1, 2))
        factory = HybridHeightFactory(delta=delta, sigma=sigma, orography=orography)
        self.cube.add_aux_factory(factory)
        return factory

    def test_aux_factory(self, aux_factory):
        # A derived coordinate provided by an aux factory.
        derived_coord = aux_factory.make_coord(self.cube.coord_dims)
        assert self.cube.coord_dims(derived_coord) == (0, 1, 2)

    def test_equivalent_coord_not_instance(self):
        # An equivalent coordinate (same metadata, different instance) is
        # resolved via the fallback coordinate lookup.
        equivalent = self.x_coord.copy()
        assert equivalent is not self.x_coord
        assert self.cube.coord_dims(equivalent) == (0,)

    def test_no_match_raises(self):
        # A coordinate that is not on the cube and matches nothing raises.
        missing = DimCoord(points=np.array([0, 1]), long_name="missing")
        with pytest.raises(CoordinateNotFoundError):
            self.cube.coord_dims(missing)
