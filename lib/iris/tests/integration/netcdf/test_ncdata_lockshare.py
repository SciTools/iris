# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Integration tests for sharing the netCDF lock with ncdata."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

import iris

pytest.importorskip("ncdata")
pytest.importorskip("xarray")
pytest.importorskip("dask")


def test_lazy_bounds_with_shared_lock_do_not_deadlock(tmp_path):
    """Ncdata computes lazy bounds while indexing an emulated variable.

    The subprocess timeout bounds the deadlock reported in issue #7369.
    """
    script = textwrap.dedent(
        """
        from pathlib import Path
        import sys

        import iris
        import ncdata.iris_xarray
        from ncdata.threadlock_sharing import enable_lockshare
        import numpy as np
        import xarray as xr

        enable_lockshare(iris=True, xarray=True)

        path = Path(sys.argv[1]) / "test.nc"
        xr.Dataset(
            {
                "tas": ("lat", np.arange(3.0)),
                "lat_bnds": (
                    ("lat", "bnds"),
                    [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]],
                ),
            },
            coords={"lat": ("lat", [1.0, 2.0, 3.0], {"bounds": "lat_bnds"})},
        ).to_netcdf(path)

        with xr.open_dataset(path, chunks={}) as dataset:
            cubes = ncdata.iris_xarray.cubes_from_xarray(dataset)

            assert len(cubes) == 1
            cube = cubes[0]
            assert cube.name() == "tas"
            assert cube.has_lazy_data()

            latitude = cube.coord("lat")
            np.testing.assert_array_equal(latitude.points, [1.0, 2.0, 3.0])
            np.testing.assert_array_equal(
                latitude.bounds,
                [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]],
            )
            np.testing.assert_array_equal(cube.data, np.arange(3.0))
        """
    )
    env = os.environ.copy()
    iris_lib = str(Path(iris.__file__).parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (iris_lib, env.get("PYTHONPATH")) if path
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
