# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Integration tests for saving cubes to a Zarr store."""

import warnings

import dask.array as da
import dask.config
import distributed
import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

import iris
from iris.coords import AuxCoord
from iris.cube import CubeList
from iris.fileformats.cf.saver import _CFSaver
import iris.fileformats.zarr
import iris.tests.stock as stock
import iris.warnings


@pytest.fixture
def cube():
    # The signature is `realistic_4d_w_everything(w_mesh=False)`: there is no
    # `lazy` keyword, and the cube it returns holds real data.
    #
    # Its hybrid-height factory depends on an orography coordinate, which the
    # CF data model has no way to fold back into the main cube: it round
    # trips as its own top-level cube, standard name "surface_altitude", the
    # same as a plain netCDF round trip of this fixture does. So a store this
    # fixture is saved into always holds two cubes, and a single-cube load
    # names the one it wants.
    return stock.realistic_4d_w_everything()


class TestRoundTrip:
    def test_the_cube_comes_back(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        assert loaded.standard_name == cube.standard_name
        assert loaded.units == cube.units
        assert loaded.shape == cube.shape
        np.testing.assert_allclose(loaded.data, cube.data)

    def test_the_coordinates_come_back(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        saved_names = sorted(coord.name() for coord in cube.coords())
        loaded_names = sorted(coord.name() for coord in loaded.coords())
        assert loaded_names == saved_names

    def test_a_derived_coordinate_is_still_derived(self, tmp_path, cube):
        # `test_the_coordinates_come_back` cannot show this on its own:
        # `Cube.coords()` lists derived coordinates alongside the rest, so a
        # load that rebuilt "altitude" as an ordinary AuxCoord would give the
        # same list of names and pass. The factory is the thing to assert.
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        assert [factory.name() for factory in loaded.aux_factories] == [
            factory.name() for factory in cube.aux_factories
        ]
        assert [coord.name() for coord in loaded.derived_coords] == ["altitude"]
        np.testing.assert_allclose(
            loaded.coord("altitude").points, cube.coord("altitude").points
        )

    def test_the_bounds_come_back(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        for coord in cube.coords():
            if coord.has_bounds():
                np.testing.assert_allclose(
                    loaded.coord(coord.name()).bounds, coord.bounds
                )

    def test_the_cell_methods_come_back(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        assert iris.load_cube(path, cube.name()).cell_methods == cube.cell_methods

    def test_the_coordinate_system_comes_back(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        assert loaded.coord_system() == cube.coord_system()

    def test_attribute_values_come_back(self, tmp_path, cube):
        # Values, not dtypes: spec §4.5 trades the NumPy dtype of an
        # attribute for output every Zarr consumer can read.
        path = tmp_path / "out.zarr"
        cube.attributes["a_number"] = np.float32(1.5)
        cube.attributes["a_list"] = np.array([1, 2], dtype=np.int16)
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        assert loaded.attributes["a_number"] == 1.5
        assert list(loaded.attributes["a_list"]) == [1, 2]

    def test_a_masked_cube_keeps_its_mask(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        masked = cube.copy(np.ma.masked_greater(cube.data, cube.data.mean()))
        iris.save(masked, path)
        loaded = iris.load_cube(path, masked.name())
        np.testing.assert_array_equal(loaded.data.mask, masked.data.mask)

    def test_several_cubes_round_trip(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        other = cube[0].copy()
        other.rename("air_pressure")
        other.var_name = "air_pressure"
        iris.save(CubeList([cube, other]), path)
        loaded = iris.load(path)
        # Three, not two: `cube`'s hybrid-height factory always brings its
        # orography cube along as well (see the `cube` fixture above), so
        # both saved names are checked explicitly rather than trusting a
        # bare count to mean the right two cubes came back.
        assert len(loaded) == 3
        assert {one.name() for one in loaded} >= {cube.name(), other.name()}

    def test_a_group_round_trips(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        # A different name in the group than at the root: reading the
        # group and finding this name only works if `group=` was honoured,
        # where reading the root (which does not have this name) would not.
        renamed = cube.copy()
        renamed.rename("a_renamed_cube")
        renamed.var_name = "a_renamed_cube"
        iris.save(renamed, path, group="again")
        # `iris.load`/`iris.load_cube` read the root group only - see
        # "Groups" in `docs/src/user_manual/explanation/zarr_io.rst` - so a
        # named group is read through the Zarr loader directly.
        loaded = CubeList(
            iris.fileformats.zarr.load_cubes(path, group="again")
        ).extract_cube(renamed.name())
        assert loaded.shape == renamed.shape


class TestAddingToAnExistingStore:
    def test_two_cubes_with_the_same_anonymous_dimension_both_come_back_whole(
        self, tmp_path
    ):
        # A cube dimension with no dim coord is called "dim0", so two
        # unrelated cubes routinely claim that name. Sizing the second
        # cube's array from what the store already calls "dim0" silently
        # truncated it: spec §4.5's create-once rule means the dimension the
        # store holds is never resized, so the second cube needs its own.
        path = tmp_path / "out.zarr"
        short = iris.cube.Cube(
            np.arange(2.0), long_name="short", units="1", var_name="short"
        )
        tall = iris.cube.Cube(
            np.arange(3.0), long_name="tall", units="1", var_name="tall"
        )
        iris.save(short, path)
        iris.save(tall, path, mode="a")
        loaded = iris.load(path)
        np.testing.assert_array_equal(loaded.extract_cube("short").data, [0.0, 1.0])
        np.testing.assert_array_equal(loaded.extract_cube("tall").data, [0.0, 1.0, 2.0])

    def test_the_shorter_cube_second_is_whole_too(self, tmp_path):
        # The other order used to raise a bare numpy broadcasting message
        # naming neither cube nor array.
        path = tmp_path / "out.zarr"
        tall = iris.cube.Cube(
            np.arange(4.0), long_name="tall", units="1", var_name="tall"
        )
        short = iris.cube.Cube(
            np.arange(2.0), long_name="short", units="1", var_name="short"
        )
        iris.save(tall, path)
        iris.save(short, path, mode="a")
        loaded = iris.load(path)
        np.testing.assert_array_equal(
            loaded.extract_cube("tall").data, [0.0, 1.0, 2.0, 3.0]
        )
        np.testing.assert_array_equal(loaded.extract_cube("short").data, [0.0, 1.0])


class TestGlobalAttributes:
    # `_CFSaver.write` deliberately leaves the global attributes to its
    # caller under split-attribute saving, and computes `local_keys` for the
    # legacy mode. Both are format-agnostic cube logic, shared with the
    # netCDF saver - see §4.5 of the native Zarr I/O design.
    def test_globals_are_written_when_split_attributes_are_enabled(self, tmp_path):
        path = tmp_path / "out.zarr"
        cube = iris.cube.Cube(np.arange(3.0), long_name="a", units="1", var_name="a")
        cube.attributes.globals["title"] = "the title"
        cube.attributes.globals["institution"] = "Met Office"
        with iris.FUTURE.context(save_split_attrs=True):
            iris.save(cube, path)
        loaded = iris.load_cube(path)
        assert loaded.attributes.globals["title"] == "the title"
        assert loaded.attributes.globals["institution"] == "Met Office"

    def test_globals_are_written_in_the_legacy_mode_too(self, tmp_path):
        path = tmp_path / "out.zarr"
        cube = iris.cube.Cube(np.arange(3.0), long_name="a", units="1", var_name="a")
        cube.attributes["title"] = "the title"
        with iris.FUTURE.context(save_split_attrs=False):
            iris.save(cube, path)
        assert iris.load_cube(path).attributes["title"] == "the title"

    def test_cubes_that_disagree_keep_their_own_values(self, tmp_path):
        # One store cannot hold two values of one global attribute, so an
        # attribute the cubes disagree about becomes a local one on each
        # data variable, exactly as a netCDF save of the same list does.
        path = tmp_path / "out.zarr"
        first = iris.cube.Cube(
            np.arange(3.0), long_name="first", units="1", var_name="first"
        )
        first.attributes["title"] = "first"
        second = iris.cube.Cube(
            np.arange(3.0), long_name="second", units="1", var_name="second"
        )
        second.attributes["title"] = "second"
        with iris.FUTURE.context(save_split_attrs=False):
            iris.save(CubeList([first, second]), path)
        loaded = iris.load(path)
        assert loaded.extract_cube("first").attributes["title"] == "first"
        assert loaded.extract_cube("second").attributes["title"] == "second"

    def test_disagreeing_globals_are_demoted_under_split_attributes(self, tmp_path):
        path = tmp_path / "out.zarr"
        first = iris.cube.Cube(
            np.arange(3.0), long_name="first", units="1", var_name="first"
        )
        first.attributes.globals["title"] = "first"
        second = iris.cube.Cube(
            np.arange(3.0), long_name="second", units="1", var_name="second"
        )
        second.attributes.globals["title"] = "second"
        with iris.FUTURE.context(save_split_attrs=True):
            with pytest.warns(iris.warnings.IrisSaveWarning, match="title"):
                iris.save(CubeList([first, second]), path)
        loaded = iris.load(path)
        assert loaded.extract_cube("first").attributes.locals["title"] == "first"
        assert loaded.extract_cube("second").attributes.locals["title"] == "second"

    def test_the_input_cubes_are_not_modified(self, tmp_path):
        # The demotion above works on copies: `iris.save` must not rewrite
        # the caller's own cubes.
        path = tmp_path / "out.zarr"
        first = iris.cube.Cube(
            np.arange(3.0), long_name="first", units="1", var_name="first"
        )
        first.attributes.globals["title"] = "first"
        second = iris.cube.Cube(
            np.arange(3.0), long_name="second", units="1", var_name="second"
        )
        second.attributes.globals["title"] = "second"
        with iris.FUTURE.context(save_split_attrs=True):
            with pytest.warns(iris.warnings.IrisSaveWarning):
                iris.save(CubeList([first, second]), path)
        assert first.attributes.globals["title"] == "first"
        assert second.attributes.globals["title"] == "second"


class TestSaveStringsConvert:
    @staticmethod
    def _cube_with_string_coord():
        cube = iris.cube.Cube(np.arange(2.0), long_name="x", units="1")
        cube.add_aux_coord(AuxCoord(np.array(["a", "bb"]), long_name="name"), 0)
        return cube

    def test_the_converted_strings_are_stored_as_the_target_dtype(self, tmp_path):
        path = tmp_path / "out.zarr"
        with iris.fileformats.zarr.SAVE_STRINGS_CONVERT.context(as_type="T"):
            iris.save(self._cube_with_string_coord(), path)
        stored = zarr.open_group(path, mode="r")["name"]
        assert stored.dtype == np.dtype("T")
        np.testing.assert_array_equal(stored[:], ["a", "bb"])

    def test_the_input_cube_is_not_converted(self, tmp_path):
        cube = self._cube_with_string_coord()
        with iris.fileformats.zarr.SAVE_STRINGS_CONVERT.context(as_type="T"):
            iris.save(cube, tmp_path / "out.zarr")
        assert cube.coord("name").dtype == np.dtype("U2")


class TestWhatTheFormatDoesNotPromise:
    # Spec §4.5: neither of these is fixable from inside Iris. They are
    # pinned so that a zarr-python release changing one fails here.
    def test_a_missing_chunk_reads_back_filled(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        # The data variable's name is the cube's `var_name`, which this
        # fixture sets to "air_temp" - not its standard name.
        chunks = sorted((path / cube.var_name / "c").rglob("*"))
        removed = [p for p in chunks if p.is_file()][0]
        removed.unlink()
        original_masked = np.ma.count_masked(cube.data)
        # Opens cleanly, and under-reports data, with no warning of any kind:
        # both halves of that are asserted below, not only the shape, which
        # is unchanged whether the gap is filled in silence or not.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reloaded = iris.load_cube(path, cube.name())
            data = reloaded.data
        assert caught == []
        assert data.shape == cube.shape
        # The deleted chunk reads back as the array's own fill, which this
        # masked cube's decode then masks - strictly more points than the
        # cube ever declared missing, and nothing said so.
        assert np.ma.count_masked(data) > original_masked

    def test_consolidated_metadata_goes_stale(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        # Add a group behind Iris's back, without re-consolidating.
        zarr.open_group(store=path, mode="a", path="sneaked").create_array(
            "data", shape=(2,), dtype="f4", dimension_names=("x",)
        )
        reader = zarr.open_group(store=path, mode="r")
        assert "sneaked" not in list(reader.group_keys())
        # Which is why Iris re-consolidates when it adds a group itself.
        iris.save(cube, path, group="properly")
        reader = zarr.open_group(store=path, mode="r")
        assert "properly" in list(reader.group_keys())


class TestRefusals:
    def test_an_existing_store_is_not_clobbered(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        with pytest.raises(FileExistsError, match="mode"):
            iris.save(cube, path)
        # And the first save is still intact.
        assert iris.load_cube(path, cube.name()).shape == cube.shape

    def test_adding_a_name_that_exists_is_refused(self, tmp_path, cube):
        path = tmp_path / "out.zarr"
        iris.save(cube, path)
        with pytest.raises(ValueError, match=cube.var_name):
            iris.save(cube, path, mode="a")


class TestInputsTheDesignImplies:
    def test_a_big_endian_cube_round_trips(self, tmp_path):
        # A PP or GRIB load yields big-endian arrays, so this is an ordinary
        # cube to save rather than a corner. Zarr version 3 has no big-endian
        # data type, so the store is written in the platform's own order and
        # the values are the cube's - the same answer the netCDF saver has
        # always given this data.
        from iris.cube import Cube

        cube = Cube(
            np.array([1.5, -2.5, 3.5], dtype=">f4"),
            long_name="air_temperature",
            var_name="air",
            units="K",
        )
        path = tmp_path / "big_endian.zarr"
        iris.save(cube, path)

        loaded = iris.load_cube(path)
        assert loaded.dtype == np.dtype("f4")
        np.testing.assert_array_equal(loaded.data, cube.data)

    def test_a_mesh_cube_writes_cf_ugrid_structure(self, tmp_path):
        # Iris supports unstructured meshes, and a mesh cube reaching the
        # Zarr saver is ordinary: the mesh variables go through the same
        # generic path as everything else, and nothing above has proved it.
        # This is the saver's own promise, independent of what a loader can
        # rebuild from it - see the round trip below for that.
        path = tmp_path / "mesh.zarr"
        mesh_cube = stock.realistic_4d_w_everything(w_mesh=True)
        iris.save(mesh_cube, path)
        store = zarr.open_group(store=path, mode="r")

        data_var = store[mesh_cube.var_name]
        assert data_var.attrs["location"] == mesh_cube.location

        topology = store[data_var.attrs["mesh"]]
        assert topology.attrs["cf_role"] == "mesh_topology"
        assert topology.attrs["topology_dimension"] == mesh_cube.mesh.topology_dimension

        connectivity = store[topology.attrs["face_node_connectivity"]]
        assert connectivity.attrs["cf_role"] == "face_node_connectivity"
        assert "start_index" in connectivity.attrs

        # The mesh's own dimensions carry no coordinate variable of their
        # own name - that is how UGRID keeps a mesh dimension distinct from
        # an ordinary CF one.
        assert mesh_cube.mesh.face_dimension not in store.array_keys()
        assert mesh_cube.mesh.node_dimension not in store.array_keys()

    def test_a_mesh_cube_round_trips(self, tmp_path):
        path = tmp_path / "mesh.zarr"
        mesh_cube = stock.realistic_4d_w_everything(w_mesh=True)
        iris.save(mesh_cube, path)
        loaded = iris.load_cube(path, mesh_cube.name())
        assert loaded.mesh is not None
        assert loaded.location == mesh_cube.location
        assert loaded.mesh.topology_dimension == mesh_cube.mesh.topology_dimension

    def test_packed_data_round_trips(self, tmp_path, cube):
        # `packing` writes scale_factor and add_offset and narrows the dtype.
        # Both attributes are numbers the JSON conversion touches, and the
        # read side unpacks with them.
        path = tmp_path / "packed.zarr"
        iris.save(cube, path, packing="i2")
        # The data variable's name is the cube's `var_name`, which this
        # fixture sets to "air_temp" - not its standard name.
        stored = zarr.open_group(store=path, mode="r")[cube.var_name]
        assert stored.dtype == np.dtype("i2")
        assert "scale_factor" in dict(stored.attrs)
        assert "add_offset" in dict(stored.attrs)
        loaded = iris.load_cube(path, cube.name())
        # A tolerance of one stored count: loose enough for the quantisation
        # error correct packing is allowed to introduce (up to half a count),
        # tight enough that a systematic one-count bias - truncation instead
        # of rounding, say - would fail it, where the original `rtol=1e-3`
        # would not have.
        scale_factor = stored.attrs["scale_factor"]
        np.testing.assert_allclose(loaded.data, cube.data, atol=scale_factor, rtol=0)

    def test_int64_data_survives(self, tmp_path, cube):
        # The one dtype the saver has narrowing logic for. A Zarr store holds
        # int64, so `supports_dtype` answers True and nothing is narrowed -
        # which is a different answer from NETCDF3, and worth pinning.
        path = tmp_path / "int64.zarr"
        wide = cube.copy(cube.data.astype(np.int64))
        iris.save(wide, path)
        assert iris.load_cube(path, wide.name()).dtype == np.dtype("i8")

    def test_a_dtype_netcdf_has_no_fill_for_still_saves(self, tmp_path):
        # `ZarrDataset.supports_dtype` answers True for every NumPy dtype, so
        # nothing is narrowed on the way in. A dtype outside netCDF's
        # default-fill table must therefore reach the store intact: the fill
        # table is about missing values, and this data has none.
        path = tmp_path / "float16.zarr"
        narrow = iris.cube.Cube(
            np.arange(4, dtype=np.float16),
            long_name="narrow",
            units="1",
            var_name="narrow",
        )
        iris.save(narrow, path)
        loaded = iris.load_cube(path, narrow.name())
        assert loaded.dtype == np.dtype("f2")
        np.testing.assert_allclose(loaded.data, narrow.data)

    def test_a_list_of_numpy_scalars_is_an_attribute(self, tmp_path, cube):
        # `[data.min(), data.max()]` is an ordinary way to build an
        # attribute, and netCDF accepts the list it produces.
        path = tmp_path / "sequence.zarr"
        cube.attributes["probe"] = [np.float32(1.5), np.float32(2.5)]
        iris.save(cube, path)
        loaded = iris.load_cube(path, cube.name())
        np.testing.assert_allclose(loaded.attributes["probe"], [1.5, 2.5])

    def test_masked_data_with_no_default_fill_says_what_to_pass(self, tmp_path, cube):
        # The other side of the same coin: with no netCDF default for the
        # dtype there is no sentinel to declare, and the array's own fill
        # value says only what unwritten storage reads back as - so a zero
        # there would mask every valid zero. The refusal names the keyword.
        path = tmp_path / "masked16.zarr"
        narrow = cube.copy(np.ma.masked_greater(cube.data.astype(np.float16), 0.0))
        with pytest.raises(ValueError, match="fill_value"):
            iris.save(narrow, path)

    def test_an_explicit_fill_value_saves_that_masked_data(self, tmp_path, cube):
        path = tmp_path / "masked16.zarr"
        narrow = cube.copy(np.ma.masked_greater(cube.data.astype(np.float16), 0.0))
        iris.save(narrow, path, fill_value=np.float16(-99.0))
        loaded = iris.load_cube(path, narrow.name())
        np.testing.assert_array_equal(loaded.data.mask, narrow.data.mask)

    def test_a_non_ascii_attribute_survives(self, tmp_path, cube):
        # A degree sign in a title is ordinary, and netCDF's ASCII-or-bytes
        # coercion does not apply here: JSON is text.
        path = tmp_path / "unicode.zarr"
        cube.attributes["title"] = "Temperature in °C, naïve grid"
        iris.save(cube, path)
        assert iris.load_cube(path, cube.name()).attributes["title"] == (
            "Temperature in °C, naïve grid"
        )

    def test_byte_string_data_saves_as_text(self, tmp_path):
        # Fixed-width bytes are converted to fixed-length unicode on save, so
        # they are stored as text and load back as "U" data.
        path = tmp_path / "bytes.zarr"
        letters = iris.cube.Cube(
            np.array([b"a", b"b", b"c"], dtype="S1"),
            long_name="letters",
            var_name="letters",
        )
        iris.save(letters, path)
        stored = zarr.open_group(store=path, mode="r")["letters"]
        assert stored.dtype == np.dtype("U1")
        np.testing.assert_array_equal(stored[...], ["a", "b", "c"])

    @pytest.mark.parametrize("kind", ["O", "T", "U"])
    def test_string_round_trip_dtypes(self, tmp_path, kind):
        # "O" and "T" are stored as Zarr 'string', "U" as 'fixed_length_utf32',
        # and loading returns "O" for 'string' and "U" for 'fixed_length_utf32'.
        path = tmp_path / "text.zarr"
        words = ["north", "south", "east"]
        if kind == "T":
            data = np.array(words, dtype=object).astype(np.dtypes.StringDType())
        elif kind == "O":
            data = np.array(words, dtype=object)
        else:
            data = np.array(words)
        cube = iris.cube.Cube(np.zeros(3), long_name="x", var_name="x")
        cube.add_aux_coord(
            iris.coords.AuxCoord(data, long_name="words", var_name="words"), 0
        )
        iris.save(cube, path)
        stored = zarr.open_group(store=path, mode="r")["words"]
        expected_dtype = np.dtype("U5") if kind == "U" else np.dtype(object)
        loaded = iris.load_cube(path, "x").coord("words").points
        assert loaded.dtype == expected_dtype
        assert loaded.tolist() == words
        assert stored.dtype.kind == ("U" if kind == "U" else "T")

    def test_lazy_non_string_object_element_is_refused(self, tmp_path):
        # The check runs as each chunk is streamed, so the error arrives during
        # the save rather than from a scan of the whole array beforehand.
        path = tmp_path / "bad.zarr"
        values = da.from_array(np.array(["a", 1, "c", "d"], dtype=object), chunks=2)
        cube = iris.cube.Cube(np.zeros(4), long_name="x", var_name="x")
        cube.add_aux_coord(
            iris.coords.AuxCoord(values, long_name="words", var_name="words"), 0
        )
        with pytest.raises(ValueError, match="str"):
            iris.save(cube, path)


class TestDataless:
    # `Cube` supports a dataless form, and `_CFSaver` has a branch for it that
    # chooses its own dtype and fill value and writes a marker attribute.
    # Nothing else here reaches that branch. The marker is a string the Zarr
    # attribute conversion has to carry intact, which is the half of this the
    # netCDF saver does not share - compare
    # `iris.tests.integration.netcdf.test_dataless`.
    @pytest.fixture
    def dataless(self):
        return iris.cube.Cube(
            None,
            shape=(3, 4),
            long_name="testdata",
            var_name="testdata",
        )

    def test_the_store_holds_the_dataless_form(self, tmp_path, dataless):
        path = tmp_path / "dataless.zarr"
        iris.save(dataless, path)
        # The marker belongs in the store, not on the caller's cube.
        assert _CFSaver._DATALESS_ATTRNAME not in dataless.attributes
        stored = zarr.open_group(store=path, mode="r")["testdata"]
        assert stored.attrs[_CFSaver._DATALESS_ATTRNAME] == "true"
        assert stored.dtype == _CFSaver._DATALESS_DTYPE
        assert stored.fill_value == _CFSaver._DATALESS_FILLVALUE
        # No chunk was ever written, so every point reads back as the fill.
        np.testing.assert_array_equal(
            stored[...], np.full(dataless.shape, _CFSaver._DATALESS_FILLVALUE)
        )

    def test_the_cube_comes_back_dataless(self, tmp_path, dataless):
        path = tmp_path / "dataless.zarr"
        iris.save(dataless, path)
        # `load_raw`, because dataless merging is not supported yet - the
        # same reason `test_dataless` uses it for netCDF.
        (loaded,) = iris.load_raw(path)
        assert loaded.is_dataless()
        assert loaded.shape == dataless.shape
        # The marker is an implementation detail of the file, and the load
        # consumes it rather than handing it back as a cube attribute.
        assert _CFSaver._DATALESS_ATTRNAME not in loaded.attributes

    def test_a_dataless_cube_mixes_with_a_normal_one(self, tmp_path, dataless):
        path = tmp_path / "mixture.zarr"
        dataful = iris.cube.Cube(
            np.ones(dataless.shape),
            long_name="other",
            units="1",
            var_name="other",
        )
        iris.save(CubeList([dataless, dataful]), path)
        loaded = iris.load_raw(path)
        assert loaded.extract_cube("testdata").is_dataless()
        assert not loaded.extract_cube("other").is_dataless()

    def test_a_dataless_cube_takes_almost_no_space(self, tmp_path):
        # A dataless array has no chunks to write, so the store is metadata
        # and nothing else, however large the cube says it is.
        path = tmp_path / "big.zarr"
        shape = (10000, 10000)
        iris.save(iris.cube.Cube(None, shape=shape, var_name="big"), path)
        on_disk = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        # The dtype is one byte per point, so the array would be ~100 MB.
        assert on_disk < 0.1 * np.prod(shape)


class TestEveryScheduler:
    # `Saver.write_handle` puts a `ZarrDatasetVariable` into the Dask graph
    # rather than the `zarr.Array` itself, so whatever runs the graph has to
    # revive one and write through it. `TestDeferredSaving` in the `Saver`
    # unit tests pickles that graph and computes it in the same process; only
    # a distributed client proves a worker in another process can finish the
    # save. Modelled on `test_scheduler_types` in
    # `iris.tests.integration.netcdf.test_delayed_save`.
    @pytest.fixture(params=["threads", "single-threaded", "distributed"], scope="class")
    def scheduler(self, request):
        if request.param == "distributed":
            client = distributed.Client()
            with dask.config.set(scheduler="distributed"):
                yield request.param
            client.close()
        else:
            with dask.config.set(scheduler=request.param):
                yield request.param

    @pytest.fixture(params=[False, True], ids=["immediate", "delayed"])
    def save_is_delayed(self, request):
        return request.param

    def test_the_data_lands_whatever_runs_the_graph(
        self, tmp_path, scheduler, save_is_delayed
    ):
        assert dask.config.get("scheduler") == scheduler
        path = tmp_path / "out.zarr"
        expected = np.arange(24.0).reshape(4, 6)
        cube = iris.cube.Cube(
            da.from_array(expected, chunks=(2, 3)),
            standard_name="air_temperature",
            units="K",
            var_name="air_temperature",
        )
        result = iris.save(cube, path, compute=not save_is_delayed)
        assert save_is_delayed == (result is not None)
        if save_is_delayed:
            # Nothing is written until this runs - see
            # `TestDeferredSaving.test_consolidation_follows_the_last_chunk`.
            result.compute()
        np.testing.assert_array_equal(iris.load_cube(path).data, expected)
