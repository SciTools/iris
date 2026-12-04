# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Fixtures for :mod:`iris.tests.unit.analysis.maths` tests."""

import numpy as np
import pytest

from iris.coords import DimCoord
from iris.cube import Cube


@pytest.fixture
def non_matching_cubes():
    """Pair of cubes whose coordinates match in neither points nor name."""
    data = np.zeros((3, 4))
    a = DimCoord([1, 2, 3], long_name="a")
    b = DimCoord([1, 2, 3, 4], long_name="b")
    x = DimCoord([4, 5, 6], long_name="x")
    y = DimCoord([5, 6, 7, 8], long_name="y")

    cube1 = Cube(data, dim_coords_and_dims=[(a, 0), (b, 1)])
    cube2 = Cube(data, dim_coords_and_dims=[(x, 0), (y, 1)])

    return cube1, cube2


@pytest.fixture
def reversed_cubes():
    """Pair of cubes whose coordinates match in name but not points order.

    The points array on one cube is reversed with respect to the other.
    """
    data = np.zeros((3, 4))
    a1 = DimCoord([1, 2, 3], long_name="a")
    b1 = DimCoord([1, 2, 3, 4], long_name="b")
    a2 = DimCoord([3, 2, 1], long_name="a")
    b2 = DimCoord([1, 2, 3, 4], long_name="b")

    cube1 = Cube(data, dim_coords_and_dims=[(a1, 0), (b1, 1)])
    cube2 = Cube(data, dim_coords_and_dims=[(a2, 0), (b2, 1)])

    return cube1, cube2
