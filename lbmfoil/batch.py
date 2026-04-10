# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass
import itertools
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from lbmfoil.configuration import SweepRunConfig, apply_override
from lbmfoil.solver import CaseRunResult, run_case


@dataclass(frozen=True)
class SweepRunResult:
    root_dir: Path
    cases: list[CaseRunResult]


def _sweep_combinations(parameters: dict[str, list[object]]):
    keys = list(parameters.keys())
    value_lists = [parameters[k] for k in keys]
    for values in itertools.product(*value_lists):
        yield dict(zip(keys, values, strict=True))


def run_sweep(config: SweepRunConfig, dry_run: bool = False) -> SweepRunResult:
    base_case = config.base_case
    root_dir = Path(base_case.runtime.output_root)
    root_dir.mkdir(parents=True, exist_ok=True)

    results: list[CaseRunResult] = []
    summary_rows: list[dict[str, object]] = []

    for i, combo in enumerate(_sweep_combinations(config.sweep.parameters), start=1):
        case = base_case
        suffix_parts: list[str] = []
        for path, value in combo.items():
            case = apply_override(case, path, value)
            key_slug = path.replace(".", "_")
            suffix_parts.append(f"{key_slug}-{value}")

        case = apply_override(case, "case_id", f"{base_case.case_id}_sweep_{i:03d}")
        result = run_case(case, dry_run=dry_run)
        results.append(result)

        summary_rows.append(
            {
                "case_id": result.case.case_id,
                "converged": result.converged,
                "completed_steps": result.completed_steps,
                "stop_reason": result.stop_reason,
                "summary_json": str(result.artifacts.summary_json_path),
                **combo,
            }
        )

    aggregate_path = root_dir / "sweep_aggregate.json"
    with open(aggregate_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    aggregate_csv_path = root_dir / "sweep_aggregate.csv"
    if summary_rows:
        keys = list(summary_rows[0].keys())
        with open(aggregate_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary_rows)

    _plot_polar(results, root_dir / "polar_cl_cd.png")

    return SweepRunResult(root_dir=root_dir, cases=results)


def _plot_polar(results: list[CaseRunResult], out_path: Path) -> None:
    rows: list[tuple[float, float, float]] = []
    for result in results:
        summary_path = result.artifacts.summary_json_path
        if not summary_path.exists():
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        aoa = float(data.get("angle_of_attack_deg", float("nan")))
        cl = float(data.get("cl", float("nan")))
        cd = float(data.get("cd", float("nan")))
        if all(map(lambda v: v == v, [aoa, cl, cd])):
            rows.append((aoa, cl, cd))

    if not rows:
        return

    rows.sort(key=lambda x: x[0])
    aoa = [r[0] for r in rows]
    cl = [r[1] for r in rows]
    cd = [r[2] for r in rows]

    plt.figure(figsize=(10, 4), dpi=150)
    plt.subplot(1, 2, 1)
    plt.plot(aoa, cl, "o-")
    plt.xlabel("AoA [deg]")
    plt.ylabel("Cl")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(cd, cl, "o-")
    plt.xlabel("Cd")
    plt.ylabel("Cl")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
