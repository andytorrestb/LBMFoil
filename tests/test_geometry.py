# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np

from lbmfoil.geometry import generate_naca4, rasterize_polygon_mask, transform_coords


def test_naca4_generation() -> None:
    pts = generate_naca4("0012", points=200)
    assert pts.shape[0] >= 100
    assert pts.shape[1] == 2


def test_rasterize_polygon_mask() -> None:
    square = np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=float)
    mask = rasterize_polygon_mask(square, nx=30, ny=30)
    assert mask.shape == (30, 30)
    assert int(mask.sum()) > 0


def test_transform_coords_rotation() -> None:
    segment = np.array([[0.0, 0.0], [1.0, 0.0]])
    transformed = transform_coords(segment, chord=10.0, angle_deg=90.0, center=(0.0, 0.0))
    assert np.allclose(transformed[1], [0.0, 10.0], atol=1e-6)
