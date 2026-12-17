# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Test the io/__init__.py module."""

from io import BytesIO
from pathlib import Path

import pytest

import iris.fileformats as iff
import iris.io
from iris.tests import _shared_utils


class TestDecodeUri:
    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            (
                "/data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp",
                ("file", "/data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp", None),
            ),
            (
                r"C:\data\local\someDir\PP\COLPEX\COLPEX_16a_pj001.pp",
                ("file", r"C:\data\local\someDir\PP\COLPEX\COLPEX_16a_pj001.pp", None),
            ),
            (
                "file:///data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp",
                ("file", "///data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp", None),
            ),
            (
                "https://www.somehost.com:8080/resource/thing.grib",
                ("https", "//www.somehost.com:8080/resource/thing.grib", None),
            ),
            (
                "file:////data/users/joe.bloggs/air_pressure#mode=nczarr,file",
                (
                    "file",
                    "////data/users/joe.bloggs/air_pressure",
                    "mode=nczarr,file",
                ),
            ),
            (
                "file:////data/users/joe.bloggs/air_pressure#mode=file",
                (
                    "file",
                    "////data/users/joe.bloggs/air_pressure",
                    "mode=file",
                ),
            ),
            (
                "/data/local/someDir/2013-11-25T13:49:17.632797",
                ("file", "/data/local/someDir/2013-11-25T13:49:17.632797", None),
            ),
            (
                "/data/local/someDir/air_pressure.zarr",
                ("file", "/data/local/someDir/air_pressure.zarr", None),
            ),
        ],
    )
    def test_decode_uri__str(self, uri, expected):
        assert iris.io.decode_uri(uri) == expected

    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            (
                "/data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp",
                ("file", "/data/local/someDir/PP/COLPEX/COLPEX_16a_pj001.pp", None),
            ),
            (
                r"C:\data\local\someDir\PP\COLPEX\COLPEX_16a_pj001.pp",
                ("file", r"C:\data\local\someDir\PP\COLPEX\COLPEX_16a_pj001.pp", None),
            ),
            (
                "/data/local/someDir/2013-11-25T13:49:17.632797",
                ("file", "/data/local/someDir/2013-11-25T13:49:17.632797", None),
            ),
        ],
    )
    def test_decode_uri__path(self, uri, expected):
        assert iris.io.decode_uri(Path(uri)) == expected


class TestCategoriseUri:
    """`_categorise_uri` groups URIs by the handler that will take them.

    `iris.loading._generate_cubes` and
    `iris.fileformats.netcdf.ugrid_load.load_meshes` both group on the
    category, so the two must agree about what an NCZarr target is.
    """

    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            (
                "/data/forecast.nc",
                ("file", "file", "/data/forecast.nc"),
            ),
            (
                "/data/forecast.zarr",
                ("file", "file", "/data/forecast.zarr"),
            ),
            (
                "s3://bucket/forecast.zarr",
                ("s3", "s3", "//bucket/forecast.zarr"),
            ),
            (
                "https://example.com/forecast.nc",
                ("https", "https", "//example.com/forecast.nc"),
            ),
            (
                "file:///data/forecast.zarr#mode=nczarr,file",
                ("nczarr", "file", "///data/forecast.zarr#mode=nczarr,file"),
            ),
        ],
    )
    def test_categorise_uri(self, uri, expected):
        assert iris.io._categorise_uri(uri) == expected

    def test_an_nczarr_fragment_outranks_its_scheme(self):
        # The whole reason the category is not simply the scheme: these two
        # share one and need different handlers.
        plain = iris.io._categorise_uri("file:///data/forecast.zarr")
        nczarr = iris.io._categorise_uri("file:///data/forecast.zarr#mode=nczarr,file")
        assert plain[1] == nczarr[1] == "file"
        assert plain[0] != nczarr[0]

    def test_the_fragment_is_folded_back_into_the_part(self):
        # A handler is handed a URI to reopen, so it needs the fragment.
        _category, _scheme, part = iris.io._categorise_uri(
            "file:///data/forecast.zarr#mode=nczarr,file"
        )
        assert part.endswith("#mode=nczarr,file")


class TestGroupUrisByCategory:
    def test_empty(self):
        assert iris.io._group_uris_by_category([]) == []

    def test_single_uri_string(self):
        assert iris.io._group_uris_by_category("https://example.com/data") == [
            ("https", [("https", "https", "//example.com/data")])
        ]

    def test_multiple_schemes_are_sorted_and_grouped(self):
        uris = [
            "https://example.com/z.nc",
            "http://example.com/b.nc",
            "file:///data/a.nc",
            "http://example.com/a.nc",
        ]

        assert iris.io._group_uris_by_category(uris) == [
            ("file", [("file", "file", "///data/a.nc")]),
            (
                "http",
                [
                    ("http", "http", "//example.com/a.nc"),
                    ("http", "http", "//example.com/b.nc"),
                ],
            ),
            ("https", [("https", "https", "//example.com/z.nc")]),
        ]

    def test_fromcdl_object_is_single_input(self):
        class Dataset:
            fromcdl = True

            def __iter__(self):
                yield "https://example.com/ignored"

        dataset = Dataset()
        assert iris.io._group_uris_by_category(dataset) == [
            ("data", [("data", "data", dataset)])
        ]


class TestFileFormatPicker:
    def test_known_formats(self, request):
        _shared_utils.assert_string(
            request,
            str(iff.FORMAT_AGENT),
            _shared_utils.get_result_path(("file_load", "known_loaders.txt")),
        )

    @_shared_utils.skip_data
    @pytest.mark.parametrize(
        # ways to test the format picker = list of (format-name, file-spec)
        ("expected_format_name", "file_spec"),
        [
            (
                "NetCDF",
                ["NetCDF", "global", "xyt", "SMALL_total_column_co2.nc"],
            ),
            (
                "NetCDF 64 bit offset format",
                ["NetCDF", "global", "xyt", "SMALL_total_column_co2.nc.k2"],
            ),
            (
                "NetCDF_v4",
                ["NetCDF", "global", "xyt", "SMALL_total_column_co2.nc4.k3"],
            ),
            (
                "NetCDF_v4",
                ["NetCDF", "global", "xyt", "SMALL_total_column_co2.nc4.k4"],
            ),
            ("UM Fieldsfile (FF) post v5.2", ["FF", "n48_multi_field"]),
            (
                "GRIB",
                ["GRIB", "grib1_second_order_packing", "GRIB_00008_FRANX01"],
            ),
            ("GRIB", ["GRIB", "jpeg2000", "file.grib2"]),
            ("UM Post Processing file (PP)", ["PP", "simple_pp", "global.pp"]),
            (
                "UM Post Processing file (PP) little-endian",
                ["PP", "little_endian", "qrparm.orog.pp"],
            ),
            (
                "UM Fieldsfile (FF) ancillary",
                ["FF", "ancillary_fixed_length_header"],
            ),
            #            ('BUFR',
            #                ['BUFR', 'mss', 'BUFR_Samples',
            #                 'JUPV78_EGRR_121200_00002501']),
            (
                "NIMROD",
                [
                    "NIMROD",
                    "uk2km",
                    "WO0000000003452",
                    "201007020900_u1096_ng_ey00_visibility0180_screen_2km",
                ],
            ),
        ],
        #            ('NAME',
        #                ['NAME', '20100509_18Z_variablesource_12Z_VAAC',
        #                 'Fields_grid1_201005110000.txt']),
    )
    def test_format_picker(self, expected_format_name, file_spec):
        # test that each filespec is identified as the expected format
        test_path = _shared_utils.get_data_path(file_spec)
        with open(test_path, "rb") as test_file:
            a = iff.FORMAT_AGENT.get_spec(test_path, test_file)
            assert a.name == expected_format_name

    @pytest.mark.parametrize("header_length", [21, 80, 41, 42])
    def test_format_picker_nodata(self, header_length):
        # The following is to replace the above at some point as no real files
        # are required.
        # (Used binascii.unhexlify() to convert from hex to binary)

        # Packaged grib, magic number offset by set length, this length is
        # specific to WMO bulletin headers
        binary_string = header_length * b"\x00" + b"GRIB" + b"\x00" * 100
        with BytesIO(b"rw") as bh:
            bh.write(binary_string)
            bh.name = "fake_file_handle"
            a = iff.FORMAT_AGENT.get_spec(bh.name, bh)
        assert a.name == "GRIB"

    def test_open_dap(self):
        # tests that *ANY* http or https URL is seen as an OPeNDAP service.
        # This may need to change in the future if other protocols are
        # supported.
        DAP_URI = "https://geoport.whoi.edu/thredds/dodsC/bathy/gom15"
        a = iff.FORMAT_AGENT.get_spec(DAP_URI, None)
        assert a.name == "NetCDF OPeNDAP"

    def test_nczarr_url_without_zarr_suffix(self):
        uri = "file:////data/users/joe.bloggs/air_pressure#mode=nczarr,file"
        a = iff.FORMAT_AGENT.get_spec(uri, None)
        assert a.name == "NcZarr"
