# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

from matplotlib.path import Path as MplPath
import numpy as np

from lbmfoil.configuration import GeometryConfig


@dataclass(frozen=True)
class GeometryData:
    coords: np.ndarray
    mask: np.ndarray
    center: tuple[float, float]
    chord: float


def _naca4_parameters(code: str) -> tuple[float, float, float]:
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"NACA code must be 4 digits, got '{code}'")
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    return m, p, t


def generate_naca4(code: str, points: int = 300) -> np.ndarray:
    m, p, t = _naca4_parameters(code)
    points = max(points, 40)

    beta = np.linspace(0.0, math.pi, points // 2)
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    if m > 0 and p > 0:
        lead = x < p
        trail = ~lead
        yc[lead] = m / (p**2) * (2 * p * x[lead] - x[lead] ** 2)
        yc[trail] = m / ((1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[trail] - x[trail] ** 2)
        dyc_dx[lead] = 2 * m / (p**2) * (p - x[lead])
        dyc_dx[trail] = 2 * m / ((1 - p) ** 2) * (p - x[trail])

    theta = np.arctan(dyc_dx)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    upper = np.column_stack([xu[::-1], yu[::-1]])
    lower = np.column_stack([xl[1:], yl[1:]])
    return np.vstack([upper, lower])


def load_dat(path: str | Path) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            pts.append((x, y))

    if len(pts) < 10:
        raise ValueError(f"DAT file '{path}' has too few coordinate rows")

    return np.asarray(pts, dtype=float)


def transform_coords(
    coords: np.ndarray,
    chord: float,
    angle_deg: float,
    center: tuple[float, float],
) -> np.ndarray:
    scaled = coords * chord
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    rotated = scaled @ rot.T
    shifted = rotated + np.array(center, dtype=float)
    return shifted


def rasterize_polygon_mask(coords: np.ndarray, nx: int, ny: int) -> np.ndarray:
    path = MplPath(coords, closed=True)
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    samples = np.column_stack([xs.ravel(), ys.ravel()])
    inside = path.contains_points(samples)
    return inside.reshape((nx, ny))


def build_geometry(geometry: GeometryConfig, nx: int, ny: int, aoa_deg: float) -> GeometryData:
    if geometry.kind.lower() == "naca4":
        base = generate_naca4(geometry.naca_code, geometry.points)
    elif geometry.kind.lower() == "dat":
        if not geometry.dat_path:
            raise ValueError("geometry.dat_path is required for DAT geometry")
        base = load_dat(geometry.dat_path)
    else:
        raise ValueError(f"Unsupported geometry kind '{geometry.kind}'")

    center = (geometry.center_x_fraction * nx, geometry.center_y_fraction * ny)
    angle = aoa_deg + geometry.angle_offset_deg
    transformed = transform_coords(base, geometry.chord_cells, angle, center)
    mask = rasterize_polygon_mask(transformed, nx, ny)

    return GeometryData(
        coords=transformed,
        mask=mask,
        center=center,
        chord=float(geometry.chord_cells),
    )
