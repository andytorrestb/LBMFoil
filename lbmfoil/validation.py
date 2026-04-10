# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReferenceComparison:
    reference_name: str
    available: bool
    metrics: dict[str, float]
    notes: str


def load_reference_data(path: str | Path) -> dict[str, Any]:
    """Validation hook scaffold: load reference data for future benchmark comparisons."""
    return {"path": str(path), "status": "stub"}


def compare_to_reference(sim_summary: dict[str, float], reference: dict[str, Any]) -> ReferenceComparison:
    """Validation hook scaffold: metrics will be expanded in Phase 5 benchmark integration."""
    return ReferenceComparison(
        reference_name=str(reference.get("path", "unknown")),
        available=False,
        metrics={},
        notes="Reference comparison scaffold only; no benchmark metric computed yet.",
    )
