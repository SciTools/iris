# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Interpolation benchmark tests."""

import numpy as np

import iris
from iris.analysis import Linear, Nearest

from .generate_data.stock import realistic_4d_w_everything


class RectilinearInterpolation:
    """Benchmarks for rectilinear interpolation of a cube."""

    params = [["linear", "nearest"], [False, True]]
    param_names = ["Method", "Lazy data"]

    def setup(self, method: str, lazy: bool) -> None:
        cube = realistic_4d_w_everything(lazy=lazy)
        self.cube = cube
        lat_coord = cube.coord("grid_latitude")
        lon_coord = cube.coord("grid_longitude")
        self.sample_points = [
            (
                "grid_latitude",
                np.linspace(lat_coord.points[0], lat_coord.points[-1], 100),
            ),
            (
                "grid_longitude",
                np.linspace(lon_coord.points[0], lon_coord.points[-1], 90),
            ),
        ]
        self.scheme = Linear() if method == "linear" else Nearest()

    def time_interpolate(self, method: str, lazy: bool) -> None:
        # Interpolate, then realise the result.
        out_cube = self.cube.interpolate(self.sample_points, self.scheme)
        out_cube.data

    def time_interpolate_no_realise(self, method: str, lazy: bool) -> None:
        # Interpolate without realising the result. For lazy input this
        # stays deferred, which is the improvement from #6084.
        self.cube.interpolate(self.sample_points, self.scheme)

    def tracemalloc_interpolate(self, method: str, lazy: bool) -> None:
        # Interpolate, then realise the result.
        out_cube = self.cube.interpolate(self.sample_points, self.scheme)
        out_cube.data

    tracemalloc_interpolate.number = 3  # type: ignore[attr-defined]
