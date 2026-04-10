# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass

from lbmfoil.configuration import CaseConfig


@dataclass(frozen=True)
class ResourceEstimate:
    estimated_bytes: int
    estimated_gb: float
    limit_bytes: int
    limit_gb: float
    ok: bool
    message: str


def estimate_memory_bytes(case: CaseConfig) -> int:
    cells = case.domain.nx * case.domain.ny
    q = 9
    per_cell_doubles = (q * 2) + 2 + 1
    raw = cells * per_cell_doubles * 8

    # Safety factor for temporary arrays, overhead, and plotting buffers.
    with_overhead = int(raw * 2.2)
    return with_overhead


def preflight_resource_check(case: CaseConfig) -> ResourceEstimate:
    estimated = estimate_memory_bytes(case)
    limit_gb = case.runtime.hard_ram_limit_gb
    limit_bytes = int(limit_gb * (1024**3))
    ok = estimated <= limit_bytes

    message = (
        "Preflight resource check passed"
        if ok
        else (
            "Estimated memory footprint exceeds hard limit. "
            "Reduce domain size/chord or increase hard_ram_limit_gb."
        )
    )

    return ResourceEstimate(
        estimated_bytes=estimated,
        estimated_gb=estimated / (1024**3),
        limit_bytes=limit_bytes,
        limit_gb=limit_gb,
        ok=ok,
        message=message,
    )
