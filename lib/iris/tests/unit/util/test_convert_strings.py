# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Test function :func:`iris.util.convert_strings`."""

import dask.array as da
import numpy as np
import numpy.ma as ma
import pytest

from iris._lazy_data import is_lazy_data
from iris.aux_factory import HybridHeightFactory
from iris.coords import AncillaryVariable, AuxCoord, CellMeasure, DimCoord
from iris.cube import Cube, CubeList
from iris.util import convert_strings

# The 'T' (StringDType) dtype is only available from NumPy 2. The library
# supports NumPy >= 1.24, so tests needing 'T' are skipped on older NumPy.
requires_numpy_2 = pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.0.0",
    reason="The 'T' (StringDType) dtype requires NumPy 2.",
)
STRING_KINDS = ["U", "O", pytest.param("T", marks=requires_numpy_2)]


def _strings(kind, values):
    """Build a string array of the given dtype kind from nested lists."""
    array = np.array(values, dtype="U3")
    if kind == "U":
        result = array
    elif kind == "O":
        result = array.astype(object)
    elif kind == "S":
        result = array.astype("S3")
    else:
        result = array.astype(np.dtypes.StringDType())
    return result


def make_cube(kind="U"):
    """A cube with string data, an aux coord, a cell measure and an ancillary."""
    cube = Cube(_strings(kind, [["a", "b", "c"], ["d", "e", "f"]]), long_name="labels")
    cube.add_dim_coord(DimCoord([0, 1], long_name="time"), 0)
    cube.add_aux_coord(AuxCoord(_strings(kind, ["p", "q", "r"]), long_name="name"), 1)
    cube.add_cell_measure(
        CellMeasure(
            _strings(kind, [["x", "y", "z"], ["u", "v", "w"]]),
            measure="area",
            long_name="cm",
        ),
        (0, 1),
    )
    cube.add_ancillary_variable(
        AncillaryVariable(
            _strings(kind, [["1", "2", "3"], ["4", "5", "6"]]), long_name="anc"
        ),
        (0, 1),
    )
    return cube


def make_mixed_cube():
    """A cube where only the aux coord holds strings."""
    cube = Cube(np.arange(6.0).reshape(2, 3), long_name="values")
    cube.add_dim_coord(DimCoord([0, 1], long_name="time"), 0)
    cube.add_aux_coord(AuxCoord(np.array(["p", "q", "r"]), long_name="name"), 1)
    cube.add_cell_measure(
        CellMeasure(np.arange(6.0).reshape(2, 3), measure="area"), (0, 1)
    )
    cube.add_ancillary_variable(AncillaryVariable(np.arange(6).reshape(2, 3)), (0, 1))
    return cube


def make_factory_cube(string_orography):
    """A hybrid-height cube, with optionally string-valued orography."""
    cube = Cube(np.zeros((2, 3, 4)), long_name="air_temperature")
    delta = AuxCoord(np.array([10.0, 20.0]), long_name="level_height", units="m")
    sigma = AuxCoord(np.array([0.1, 0.2]), long_name="sigma", units="1")
    if string_orography:
        orog_points = np.full((3, 4), "100", dtype="U3")
    else:
        orog_points = np.full((3, 4), 100.0)
    orography = AuxCoord(orog_points, long_name="surface_altitude", units="m")
    cube.add_aux_coord(delta, 0)
    cube.add_aux_coord(sigma, 0)
    cube.add_aux_coord(orography, (1, 2))
    cube.add_aux_factory(
        HybridHeightFactory(delta=delta, sigma=sigma, orography=orography)
    )
    return cube


def _components(cube):
    """All stored components of a cube, as a tuple."""
    return (
        *cube.dim_coords,
        *cube.aux_coords,
        *cube.cell_measures(),
        *cube.ancillary_variables(),
    )


class TestDtypeConversion:
    @pytest.mark.parametrize("kind", STRING_KINDS)
    @pytest.mark.parametrize(
        "as_type", ["U5", pytest.param("T", marks=requires_numpy_2), object]
    )
    def test_cube_and_components_cast(self, kind, as_type):
        cube = make_cube(kind)
        result = convert_strings(cube, as_type)

        expected = np.dtype(as_type)
        assert result.dtype == expected
        assert result.aux_coords[0].dtype == expected
        assert result.cell_measures()[0].dtype == expected
        assert result.ancillary_variables()[0].dtype == expected

    @pytest.mark.parametrize("kind", STRING_KINDS)
    def test_standalone_components_cast(self, kind):
        coord = AuxCoord(_strings(kind, ["p", "q"]), long_name="name")
        measure = CellMeasure(_strings(kind, ["x", "y"]), measure="area")
        variable = AncillaryVariable(_strings(kind, ["1", "2"]))

        for component in (coord, measure, variable):
            result = convert_strings(component, "U5")
            assert result is not component
            assert result.dtype == np.dtype("U5")
            assert component.dtype.kind == np.dtype(kind).kind

    def test_truncating_cast_follows_numpy(self):
        cube = Cube(np.array(["abc", "de"]))
        result = convert_strings(cube, "U2")
        assert result.data.tolist() == ["ab", "de"]

    def test_as_type_none_keeps_dtype(self):
        cube = make_cube("U")
        result = convert_strings(cube)
        assert result is cube

    @pytest.mark.parametrize("as_type", ["f8", "i4", "M8[s]"])
    def test_non_string_as_type_rejected(self, as_type):
        with pytest.raises(ValueError, match="string dtype"):
            convert_strings(make_cube("U"), as_type)

    def test_numeric_only_cube_returns_same_object(self):
        cube = make_mixed_cube()
        cube.remove_coord("name")
        assert convert_strings(cube, "U5") is cube

    def test_numeric_standalone_returns_same_object(self):
        coord = DimCoord([0, 1, 2], long_name="time")
        measure = CellMeasure(np.arange(3.0), measure="area")
        variable = AncillaryVariable(np.arange(3))
        for component in (coord, measure, variable):
            assert convert_strings(component, "U5") is component

    def test_lazy_cast_stays_lazy(self):
        cube = make_cube("U")
        cube.data = da.from_array(cube.data, chunks=2)
        result = convert_strings(cube, "U5")
        assert result.has_lazy_data()
        assert result.dtype == np.dtype("U5")
        assert result.data.tolist() == [["a", "b", "c"], ["d", "e", "f"]]


class TestFillMasked:
    @pytest.mark.parametrize("kind", STRING_KINDS)
    def test_masked_elements_filled(self, kind):
        data = ma.masked_array(_strings(kind, ["a", "b"]), mask=[False, True])
        cube = Cube(data)
        result = convert_strings(cube, fill_masked="?")
        assert not np.ma.isMaskedArray(result.core_data())
        assert result.data.tolist() == ["a", "?"]

    def test_lazy_masked_filled_lazily(self):
        data = ma.masked_array(np.array(["a", "b"]), mask=[True, False])
        cube = Cube(da.from_array(data, chunks=1))
        result = convert_strings(cube, fill_masked="?")
        assert result.has_lazy_data()
        assert not ma.isMaskedArray(result.data)
        assert result.data.tolist() == ["?", "b"]

    def test_fill_too_long_for_as_type(self):
        cube = make_cube("O")
        with pytest.raises(ValueError, match="too long"):
            convert_strings(cube, "U2", fill_masked="abc")

    def test_fill_too_long_for_lazy_fixed_width(self):
        data = da.from_array(np.array(["a", "b"]), chunks=1)
        with pytest.raises(ValueError, match="too long"):
            convert_strings(Cube(data), "U2", fill_masked="abc")

    def test_fill_too_long_for_existing_fixed_width(self):
        cube = make_cube("U")
        with pytest.raises(ValueError, match="too long"):
            convert_strings(cube, fill_masked="abcd")

    def test_unmasked_string_array_unchanged(self):
        cube = make_cube("U")
        assert convert_strings(cube, fill_masked="?") is cube

    def test_masked_non_string_not_filled(self):
        data = ma.masked_array(np.arange(3), mask=[True, False, False])
        cube = Cube(data)
        result = convert_strings(cube, "U5", fill_masked="?")
        assert result is cube
        assert ma.isMaskedArray(result.core_data())

    @requires_numpy_2
    @pytest.mark.parametrize("kind", ["O", "T"])
    def test_nul_fill_kept_by_object_and_stringdtype(self, kind):
        data = ma.masked_array(_strings(kind, ["a", "b"]), mask=[True, False])
        result = convert_strings(Cube(data), fill_masked="\0")
        assert result.data.tolist() == ["\0", "b"]

    def test_nul_fill_lost_in_fixed_width(self):
        # NumPy strips trailing NULs from fixed-width 'U' values on readback.
        data = ma.masked_array(_strings("U", ["a", "b"]), mask=[True, False])
        result = convert_strings(Cube(data), "U3", fill_masked="\0")
        assert result.data.tolist() == ["", "b"]


class TestOutOfPlaceCopying:
    def test_unchanged_cube_returned_by_identity(self):
        cube = make_cube("U")
        assert convert_strings(cube, "U3") is cube

    def test_only_modified_components_copied(self):
        cube = make_mixed_cube()
        result = convert_strings(cube, "U3")

        assert result is not cube
        assert result.aux_coords[0] is not cube.aux_coords[0]
        assert result.dim_coords[0] is cube.dim_coords[0]
        assert result.cell_measures()[0] is cube.cell_measures()[0]
        assert result.ancillary_variables()[0] is cube.ancillary_variables()[0]
        assert result.core_data() is cube.core_data()

    def test_input_cube_unchanged(self):
        cube = make_mixed_cube()
        before = cube.aux_coords[0]
        convert_strings(cube, "U3")
        assert cube.aux_coords[0] is before
        assert cube.aux_coords[0].dtype == np.dtype("U1")

    def test_metadata_copied(self):
        cube = make_mixed_cube()
        result = convert_strings(cube, "U3")
        assert result.metadata == cube.metadata
        assert result.metadata is not cube.metadata

    def test_bounds_converted_on_modified_coord(self):
        cube = make_mixed_cube()
        coord = AuxCoord(
            np.array(["p", "q", "r"]),
            bounds=np.array([["a", "b"], ["c", "d"], ["e", "f"]]),
            long_name="bounded",
        )
        cube.remove_coord("name")
        cube.add_aux_coord(coord, 1)
        result = convert_strings(cube, "U3")
        new_coord = result.coord("bounded")
        assert new_coord is not coord
        assert new_coord.bounds.tolist() == coord.bounds.tolist()
        assert new_coord.dtype == np.dtype("U3")
        assert new_coord.bounds.dtype == np.dtype("U3")
        # The original coord's bounds are not changed.
        assert coord.bounds.dtype == np.dtype("U1")


class TestCoordBounds:
    def test_string_bounds_with_numeric_points(self):
        points = np.array([1.0, 2.0])
        coord = AuxCoord(points, bounds=np.array([["a", "b"], ["c", "d"]]))
        result = convert_strings(coord, "U3")
        assert result.bounds.dtype == np.dtype("U3")
        assert result.bounds.tolist() == [["a", "b"], ["c", "d"]]
        assert result.core_points().dtype == points.dtype
        assert result.core_points().tolist() == points.tolist()

    @pytest.mark.parametrize("kind", STRING_KINDS)
    def test_string_bounds_of_any_kind(self, kind):
        coord = AuxCoord(np.array([1, 2]), bounds=_strings(kind, [["a", "b"]] * 2))
        result = convert_strings(coord, "U3")
        assert result.bounds.dtype == np.dtype("U3")

    def test_string_points_with_numeric_bounds(self):
        bounds = np.array([[0.5, 1.5], [1.5, 2.5]])
        coord = AuxCoord(np.array(["p", "q"]), bounds=bounds)
        result = convert_strings(coord, "U3")
        assert result.dtype == np.dtype("U3")
        assert result.bounds.dtype == bounds.dtype
        assert result.bounds.tolist() == bounds.tolist()

    def test_bounds_in_place(self):
        coord = AuxCoord(np.array([1, 2]), bounds=np.array([["a", "b"]] * 2))
        result = convert_strings(coord, "U3", in_place=True)
        assert result is coord
        assert coord.bounds.dtype == np.dtype("U3")

    def test_bounds_in_cube_out_of_place(self):
        cube = make_mixed_cube()
        coord = AuxCoord(
            np.array([1, 2, 3]),
            bounds=np.array([["a", "b"], ["c", "d"], ["e", "f"]]),
            long_name="bounded",
        )
        cube.add_aux_coord(coord, 1)
        result = convert_strings(cube, "U3")
        assert result.coord("bounded").bounds.dtype == np.dtype("U3")
        assert cube.coord("bounded").bounds.dtype == np.dtype("U1")

    def test_masked_bounds_filled(self):
        bounds = ma.masked_array([["a", "b"], ["c", "d"]], mask=[[1, 0], [0, 0]])
        coord = AuxCoord(np.array([1, 2]), bounds=bounds)
        result = convert_strings(coord, "U3", fill_masked="-")
        assert not ma.isMaskedArray(result.bounds)
        assert result.bounds.tolist() == [["-", "b"], ["c", "d"]]

    def test_lazy_bounds_stay_lazy(self):
        bounds = da.from_array(np.array([["a", "b"], ["c", "d"]]), chunks=1)
        coord = AuxCoord(np.array([1, 2]), bounds=bounds)
        result = convert_strings(coord, "U3")
        assert result.has_lazy_bounds()
        assert result.bounds.dtype == np.dtype("U3")

    def test_standalone_modified_and_unchanged(self):
        coord = AuxCoord(np.array(["p"]), long_name="name")
        result = convert_strings(coord, "U5")
        assert result is not coord
        assert result.dtype == np.dtype("U5")
        assert coord.dtype == np.dtype("U1")

        numeric = DimCoord([0, 1], long_name="time")
        assert convert_strings(numeric, "U5") is numeric

    def test_shared_component_not_changed_in_other_cube(self):
        shared = AuxCoord(np.array(["p", "q", "r"]), long_name="shared")
        first = make_mixed_cube()
        second = make_mixed_cube()
        first.remove_coord("name")
        second.remove_coord("name")
        first.add_aux_coord(shared, 1)
        second.add_aux_coord(shared, 1)

        result = convert_strings(first, "U3")
        assert second.coord("shared") is shared
        assert shared.dtype == np.dtype("U1")
        assert result.coord("shared") is not shared

    def test_factory_dependencies_remapped(self):
        cube = make_factory_cube(string_orography=True)
        orography = cube.coord("surface_altitude")

        result = convert_strings(cube, "U20")
        new_orography = result.coord("surface_altitude")

        assert new_orography is not orography
        factory = result.aux_factories[0]
        assert factory.dependencies["orography"] is new_orography
        assert cube.aux_factories[0].dependencies["orography"] is orography

    def test_factory_unchanged_dependencies_shared(self):
        cube = make_factory_cube(string_orography=False)
        cube.add_aux_coord(AuxCoord(np.array(["x", "y"]), long_name="label"), 0)

        result = convert_strings(cube, "U5")
        factory = result.aux_factories[0]
        assert result.coord("label").dtype == np.dtype("U5")
        for name, coord in cube.aux_factories[0].dependencies.items():
            assert factory.dependencies[name] is coord

    def test_cubelist_returns_cubelist(self):
        cubes = CubeList([make_mixed_cube(), make_cube("U")])
        result = convert_strings(cubes, "U3")
        assert isinstance(result, CubeList)
        assert result[1] is cubes[1]
        assert result[0] is not cubes[0]


class TestInPlace:
    @requires_numpy_2
    def test_cube_modified_in_place(self):
        cube = make_cube("U")
        coord = cube.aux_coords[0]
        result = convert_strings(cube, "T", in_place=True)

        assert result is cube
        assert cube.dtype == np.dtype("T")
        assert cube.aux_coords[0] is coord
        assert coord.dtype == np.dtype("T")

    def test_no_new_objects_created(self):
        cube = make_mixed_cube()
        before = [cube, *_components(cube), cube.core_data()]
        coord = cube.coord("name")
        assert np.all(coord.core_points() == ["p", "q", "r"])
        assert coord.dtype == "U1"
        before_coord_points = coord.core_points()

        # Using 'in_place', the coord data is changed but the coord itself is "the same"
        #  -that is, it has the same id (though data + dtype changed!)
        result = convert_strings(cube, "U3", in_place=True)

        assert result is cube

        # Only the aux coord changed, so the cube + data array are untouched.
        after = [cube, *_components(cube), cube.core_data()]
        assert after == before

        # Nevertheless, the coord data + dtype changed "in-place"
        assert cube.coord("name") == coord
        after_points = coord.core_points()
        assert after_points is not before_coord_points
        assert np.all(after_points == before_coord_points)
        assert coord.dtype == "U3"

    def test_unchanged_components_not_touched(self):
        cube = make_mixed_cube()
        measure = cube.cell_measures()[0]
        variable = cube.ancillary_variables()[0]
        dim = cube.dim_coords[0]
        convert_strings(cube, "U3", in_place=True)
        assert cube.cell_measures()[0] is measure
        assert cube.ancillary_variables()[0] is variable
        assert cube.dim_coords[0] is dim

    def test_standalone_modified_in_place(self):
        coord = AuxCoord(np.array(["p"]), long_name="name")
        result = convert_strings(coord, "U5", in_place=True)
        assert result is coord
        assert coord.dtype == np.dtype("U5")

    @requires_numpy_2
    def test_standalone_cell_measure_and_ancillary_in_place(self):
        measure = CellMeasure(np.array(["x", "y"]), measure="area")
        variable = AncillaryVariable(np.array(["1", "2"]))
        for component in (measure, variable):
            result = convert_strings(component, "T", in_place=True)
            assert result is component
            assert component.dtype == np.dtype("T")

    def test_shared_component_visible_in_other_cube(self):
        shared = AuxCoord(np.array(["p", "q", "r"]), long_name="shared")
        first = make_mixed_cube()
        second = make_mixed_cube()
        first.remove_coord("name")
        second.remove_coord("name")
        first.add_aux_coord(shared, 1)
        second.add_aux_coord(shared, 1)

        convert_strings(first, "U3", in_place=True)
        assert second.coord("shared") is shared
        assert second.coord("shared").dtype == np.dtype("U3")

    def test_fill_in_place(self):
        data = ma.masked_array(_strings("U", ["a", "b"]), mask=[True, False])
        cube = Cube(data)
        convert_strings(cube, fill_masked="?", in_place=True)
        assert not ma.isMaskedArray(cube.core_data())
        assert cube.data.tolist() == ["?", "b"]

    def test_cubelist_in_place_keeps_membership(self):
        cubes = CubeList([make_cube("U"), make_cube("O")])
        result = convert_strings(cubes, "U5", in_place=True)
        assert isinstance(result, CubeList)
        assert len(result) == 2
        assert result[0] is cubes[0]
        assert result[1] is cubes[1]
        assert all(cube.dtype == np.dtype("U5") for cube in cubes)

    def test_in_place_no_change_returns_same_objects(self):
        cube = make_cube("U")
        coord = cube.aux_coords[0]
        result = convert_strings(cube, "U3", in_place=True)
        assert result is cube
        assert cube.aux_coords[0] is coord


@requires_numpy_2
class TestIterableInputs:
    def test_tuple_preserved(self):
        result = convert_strings((make_cube("U"),), "T")
        assert isinstance(result, tuple)
        assert result[0].dtype == np.dtype("T")

    def test_list_preserved(self):
        result = convert_strings([make_cube("U")], "T")
        assert type(result) is list

    def test_generator_returns_list(self):
        result = convert_strings((c for c in [make_cube("U")]), "T")
        assert type(result) is list
        assert result[0].dtype == np.dtype("T")

    def test_mixed_iterable_of_components(self):
        coord = AuxCoord(np.array(["p"]), long_name="name")
        cube = make_cube("U")
        result = convert_strings([cube, coord], "T")
        assert type(result) is list
        assert result[0].dtype == np.dtype("T")
        assert result[1].dtype == np.dtype("T")

    def test_unsupported_item_rejected(self):
        with pytest.raises(TypeError, match="Expected a Cube"):
            convert_strings(["not an iris object"], "T")


@requires_numpy_2
class TestBareArrays:
    @pytest.mark.parametrize("kind", STRING_KINDS)
    def test_single_numpy_array_cast(self, kind):
        array = _strings(kind, [["a", "b"]])
        result = convert_strings(array, "T")
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.dtype("T")
        assert result.tolist() == [["a", "b"]]

    def test_dask_array_stays_lazy(self):
        array = da.from_array(_strings("U", [["a", "b"]]), chunks=1)
        result = convert_strings(array, "T")
        assert is_lazy_data(result)
        assert result.dtype == np.dtype("T")
        assert result.compute().tolist() == [["a", "b"]]

    def test_masked_array_filled(self):
        array = ma.masked_equal(_strings("U", ["a", "b"]), "b")
        result = convert_strings(array, fill_masked="-")
        assert not ma.isMaskedArray(result)
        assert result.tolist() == ["a", "-"]

    def test_masked_array_keeps_mask_without_fill(self):
        array = ma.masked_equal(_strings("U", ["a", "b"]), "b")
        result = convert_strings(array, "T")
        assert ma.isMaskedArray(result)
        assert result.mask.tolist() == [False, True]

    def test_non_string_array_returned_as_same_object(self):
        array = np.arange(3)
        assert convert_strings(array, "T") is array

    def test_unchanged_string_array_returned_as_same_object(self):
        array = _strings("T", ["a"])
        assert convert_strings(array, "T") is array

    def test_list_of_arrays_returns_list(self):
        arrays = [_strings("U", ["a"]), _strings("O", ["b"])]
        result = convert_strings(arrays, "T")
        assert type(result) is list
        assert [r.dtype for r in result] == [np.dtype("T")] * 2

    def test_tuple_of_arrays_returns_tuple(self):
        result = convert_strings((_strings("U", ["a"]),), "T")
        assert type(result) is tuple

    def test_generator_of_arrays_returns_list(self):
        result = convert_strings((a for a in [_strings("U", ["a"])]), "T")
        assert type(result) is list

    def test_mixed_cube_and_array_iterable(self):
        cube = make_cube("U")
        result = convert_strings([cube, _strings("U", ["a"])], "T")
        assert result[0].dtype == np.dtype("T")
        assert result[1].dtype == np.dtype("T")

    def test_in_place_with_bare_array_rejected(self):
        with pytest.raises(ValueError, match="in_place=True cannot be used"):
            convert_strings(_strings("U", ["a"]), "T", in_place=True)

    def test_in_place_mixed_iterable_rejected_before_changes(self):
        cube = make_cube("U")
        with pytest.raises(ValueError, match="in_place=True cannot be used"):
            convert_strings([cube, _strings("U", ["a"])], "T", in_place=True)
        assert cube.dtype == np.dtype("U3")


class TestScalarAndDataless:
    @pytest.mark.parametrize("kind", [*STRING_KINDS, "S"])
    def test_scalar_array_cast_like_dimensioned(self, kind):
        scalar = _strings(kind, "abc").reshape(())
        result = convert_strings(scalar, "U")
        assert result.shape == ()
        assert result.dtype == np.dtype("U3")
        assert result.item() == "abc"

    def test_scalar_masked_array_filled(self):
        scalar = ma.masked_array(np.array("abc", dtype=object), mask=True)
        result = convert_strings(scalar, "U", fill_masked="xy")
        assert result.shape == ()
        assert result.item() == "xy"

    def test_bytes_array_converted_to_unicode_by_default(self):
        array = np.array([b"abc", b"de"])
        result = convert_strings(array)
        assert result.dtype == np.dtype("U3")
        assert result.tolist() == ["abc", "de"]

    def test_masked_bytes_array_filled(self):
        array = ma.masked_array(np.array([b"abc", b"de"]), mask=[False, True])
        result = convert_strings(array, fill_masked="zz")
        assert result.tolist() == ["abc", "zz"]

    def test_dataless_cube_stays_dataless(self):
        cube = Cube(shape=(2, 3), long_name="dataless")
        cube.add_aux_coord(AuxCoord(np.array(["p", "q", "r"]), long_name="n"), 1)
        result = convert_strings(cube, "O")
        assert result.is_dataless()
        assert result.shape == (2, 3)
        assert result.coord("n").dtype == np.dtype("O")

    def test_dataless_cube_unchanged_returned_by_identity(self):
        cube = Cube(shape=(2, 3), long_name="dataless")
        cube.add_aux_coord(AuxCoord(np.array([1, 2, 3]), long_name="n"), 1)
        assert convert_strings(cube, "U") is cube

    def test_dataless_cube_in_place(self):
        cube = Cube(shape=(2, 3), long_name="dataless")
        cube.add_aux_coord(
            AuxCoord(np.array(["p", "q", "r"], dtype=object), long_name="n"), 1
        )
        result = convert_strings(cube, "U", in_place=True)
        assert result is cube
        assert cube.is_dataless()
        assert cube.coord("n").dtype == np.dtype("U1")


class TestUnsizedUnicode:
    def test_object_array_width_is_longest_element(self):
        array = np.array(["a", "bbb", "cc"], dtype=object)
        result = convert_strings(array, "U")
        assert result.dtype == np.dtype("U3")
        assert result.tolist() == ["a", "bbb", "cc"]

    @requires_numpy_2
    def test_stringdtype_array_width_is_longest_element(self):
        # NumPy cannot cast T to unsized U, so the width must be found here.
        array = np.array(["a", "bbbb"], dtype=np.dtypes.StringDType())
        result = convert_strings(array, "U")
        assert result.dtype == np.dtype("U4")
        assert result.tolist() == ["a", "bbbb"]

    def test_fixed_width_unicode_keeps_its_dtype(self):
        array = np.array(["a", "b"], dtype="U10")
        result = convert_strings(array, "U")
        assert result.dtype == np.dtype("U10")

    def test_all_empty_strings_give_width_one(self):
        array = np.array(["", ""], dtype=object)
        assert convert_strings(array, "U").dtype == np.dtype("U1")

    def test_empty_array_gives_width_one(self):
        array = np.array([], dtype=object)
        assert convert_strings(array, "U").dtype == np.dtype("U1")

    def test_masked_underlying_value_counts(self):
        array = ma.masked_array(np.array(["a", "bbb"], dtype=object), [False, True])
        result = convert_strings(array, "U")
        assert result.dtype == np.dtype("U3")

    def test_fill_masked_widens_width(self):
        array = ma.masked_array(np.array(["a", "b"], dtype=object), [False, True])
        result = convert_strings(array, "U", fill_masked="missing")
        assert result.dtype == np.dtype("U7")
        assert result.tolist() == ["a", "missing"]

    def test_matches_numpy_astype_for_object_arrays(self):
        array = np.array(["ab", "c", "defg"], dtype=object)
        assert convert_strings(array, "U").dtype == array.astype("U").dtype

    def test_matches_numpy_astype_for_fixed_unicode_arrays(self):
        array = np.array(["ab", "c"], dtype="U5")
        assert convert_strings(array, "U").dtype == array.astype("U").dtype

    def test_each_array_gets_its_own_width(self):
        arrays = [np.array(["a"], dtype=object), np.array(["bbbbb"], dtype=object)]
        result = convert_strings(arrays, "U")
        assert [r.dtype for r in result] == [np.dtype("U1"), np.dtype("U5")]

    def test_cube_and_components_get_different_widths(self):
        cube = Cube(np.array(["a", "bb"], dtype=object), long_name="labels")
        cube.add_aux_coord(
            AuxCoord(np.array(["longer", "x"], dtype=object), long_name="name"), 0
        )
        result = convert_strings(cube, "U")
        assert result.dtype == np.dtype("U2")
        assert result.coord("name").dtype == np.dtype("U6")

    def test_lazy_object_array_scanned_and_stays_lazy(self):
        array = da.from_array(np.array(["a", "bbb", "cc", "dddd"], dtype=object), 2)
        result = convert_strings(array, "U")
        assert is_lazy_data(result)
        assert result.dtype == np.dtype("U4")
        assert result.compute().tolist() == ["a", "bbb", "cc", "dddd"]
        assert is_lazy_data(array)

    def test_empty_lazy_array_gives_width_one(self):
        array = da.from_array(np.array([], dtype=object), chunks=2)
        assert convert_strings(array, "U").dtype == np.dtype("U1")

    def test_lazy_source_is_not_realised_during_scan(self):
        array = da.from_array(np.array(["a", "bbb"], dtype=object), 1)
        convert_strings(array, "U")
        assert is_lazy_data(array)
