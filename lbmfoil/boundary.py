# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np


def create_obstacle_callback(mask):
    nx, ny = mask.shape

    def callback(x, y, *_):
        x_arr = np.asarray(x)
        y_arr = np.asarray(y)

        i = x_arr.astype(np.int64)
        j = y_arr.astype(np.int64)

        valid = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        out = np.zeros_like(valid, dtype=bool)
        out[valid] = mask[i[valid], j[valid]]
        return out

    return callback


def configure_boundaries(method, dh, src_name: str, initial_velocity: tuple[float, float], obstacle_mask):
    from lbmpy.session import (
        ExtrapolationOutflow,
        LatticeBoltzmannBoundaryHandling,
        NoSlip,
        UBB,
        slice_from_direction,
    )

    bh = LatticeBoltzmannBoundaryHandling(method, dh, src_name, name="bh")
    dim = dh.dim

    inflow = UBB(initial_velocity)
    stencil = method.stencil
    outflow = ExtrapolationOutflow(stencil[4], method)
    wall = NoSlip("wall")

    bh.set_boundary(inflow, slice_from_direction("W", dim))
    bh.set_boundary(outflow, slice_from_direction("E", dim))
    for direction in ("N", "S"):
        bh.set_boundary(wall, slice_from_direction(direction, dim))

    bh.set_boundary(NoSlip("obstacle"), mask_callback=create_obstacle_callback(obstacle_mask))
    return bh
