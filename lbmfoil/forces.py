# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AeroCoefficients:
    cl: float
    cd: float
    cm: float
    l_over_d: float


@dataclass(frozen=True)
class SurfaceSample:
    x: float
    y: float
    x_over_c: float
    cp: float


def _boundary_cells(mask: np.ndarray) -> np.ndarray:
    neighbors = (
        np.roll(mask, 1, axis=0)
        & np.roll(mask, -1, axis=0)
        & np.roll(mask, 1, axis=1)
        & np.roll(mask, -1, axis=1)
    )
    return mask & (~neighbors)


def _surface_normals(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi = mask.astype(float)
    gx = np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)
    gy = np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)
    nx = -gx
    ny = -gy
    norm = np.sqrt(nx**2 + ny**2) + 1e-12
    return nx / norm, ny / norm


def compute_coefficients_and_cp(
    density: np.ndarray,
    obstacle_mask: np.ndarray,
    chord: float,
    center: tuple[float, float],
    u_inf: float,
    rho_inf: float,
) -> tuple[AeroCoefficients, list[SurfaceSample]]:
    p = density / 3.0
    p_inf = rho_inf / 3.0
    q_inf = 0.5 * rho_inf * u_inf * u_inf
    if q_inf <= 0:
        raise ValueError("Dynamic pressure is non-positive")

    boundary = _boundary_cells(obstacle_mask)
    nx, ny = _surface_normals(obstacle_mask)

    cp = (p - p_inf) / q_inf

    idx = np.argwhere(boundary)
    if idx.shape[0] == 0:
        raise ValueError("No obstacle boundary cells found for force extraction")

    fx = 0.0
    fy = 0.0
    mz = 0.0
    x_ref = center[0] + 0.25 * chord
    y_ref = center[1]

    x_values = idx[:, 0].astype(float)
    x_min = float(x_values.min())

    samples: list[SurfaceSample] = []
    for x_i, y_i in idx:
        cpi = float(cp[x_i, y_i])
        pi = p_inf + cpi * q_inf

        fxi = -pi * float(nx[x_i, y_i])
        fyi = -pi * float(ny[x_i, y_i])
        fx += fxi
        fy += fyi

        dx = float(x_i) - x_ref
        dy = float(y_i) - y_ref
        mz += dx * fyi - dy * fxi

        samples.append(
            SurfaceSample(
                x=float(x_i),
                y=float(y_i),
                x_over_c=(float(x_i) - x_min) / chord,
                cp=cpi,
            )
        )

    coeff_scale = q_inf * chord
    cd = fx / coeff_scale
    cl = fy / coeff_scale
    cm = mz / (coeff_scale * chord)
    l_over_d = cl / cd if abs(cd) > 1e-12 else float("inf")

    samples.sort(key=lambda s: s.x_over_c)
    return AeroCoefficients(cl=cl, cd=cd, cm=cm, l_over_d=l_over_d), samples
