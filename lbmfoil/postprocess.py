# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from lbmfoil.configuration import CaseConfig, canonical_case_hash, case_to_dict
from lbmfoil.forces import AeroCoefficients, SurfaceSample


@dataclass(frozen=True)
class CaseArtifacts:
    case_dir: Path
    manifest_path: Path
    summary_json_path: Path
    summary_csv_path: Path
    coeff_history_csv_path: Path
    cp_csv_path: Path


def ensure_case_dir(output_root: str, case_id: str) -> Path:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    case_dir = Path(output_root) / f"{ts}_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=False)
    return case_dir


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def write_case_manifest(case: CaseConfig, case_dir: Path, extra: dict[str, Any]) -> Path:
    manifest = {
        "version": "0.1.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "case_hash": canonical_case_hash(case),
        "config": case_to_dict(case),
        "metadata": extra,
    }
    path = case_dir / "run_manifest.json"
    _write_json(path, manifest)
    return path


def export_case_outputs(
    case: CaseConfig,
    case_dir: Path,
    final_coeffs: AeroCoefficients,
    coeff_history: list[dict[str, float]],
    cp_samples: list[SurfaceSample],
    converged: bool,
    completed_steps: int,
    stop_reason: str,
) -> CaseArtifacts:
    coeff_history_path = case_dir / "coeff_history.csv"
    with open(coeff_history_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "cl", "cd", "cm", "l_over_d"])
        writer.writeheader()
        writer.writerows(coeff_history)

    cp_path = case_dir / "cp_distribution.csv"
    with open(cp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["x", "y", "x_over_c", "cp"])
        writer.writeheader()
        for sample in cp_samples:
            writer.writerow(asdict(sample))

    summary = {
        "case_id": case.case_id,
        "converged": converged,
        "completed_steps": completed_steps,
        "stop_reason": stop_reason,
        "cl": final_coeffs.cl,
        "cd": final_coeffs.cd,
        "cm": final_coeffs.cm,
        "l_over_d": final_coeffs.l_over_d,
        "angle_of_attack_deg": case.flow.angle_of_attack_deg,
        "reynolds_number": case.flow.reynolds_number,
    }

    summary_json_path = case_dir / "summary.json"
    _write_json(summary_json_path, summary)

    summary_csv_path = case_dir / "summary.csv"
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    plot_coefficient_history(coeff_history, case_dir / "coeff_history.png")
    plot_cp_distribution(cp_samples, case_dir / "cp_distribution.png")
    _write_case_report(case_dir / "engineering_report.md", summary)

    return CaseArtifacts(
        case_dir=case_dir,
        manifest_path=case_dir / "run_manifest.json",
        summary_json_path=summary_json_path,
        summary_csv_path=summary_csv_path,
        coeff_history_csv_path=coeff_history_path,
        cp_csv_path=cp_path,
    )


def _write_case_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Engineering Case Report",
        "",
        f"Case ID: {summary['case_id']}",
        f"Converged: {summary['converged']}",
        f"Completed steps: {summary['completed_steps']}",
        f"Stop reason: {summary['stop_reason']}",
        "",
        "## Aerodynamic Coefficients",
        f"- Cl: {summary['cl']:.6f}",
        f"- Cd: {summary['cd']:.6f}",
        f"- Cm: {summary['cm']:.6f}",
        f"- L/D: {summary['l_over_d']:.6f}",
        "",
        "## Conditions",
        f"- AoA [deg]: {summary['angle_of_attack_deg']}",
        f"- Reynolds number: {summary['reynolds_number']}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_coefficient_history(coeff_history: list[dict[str, float]], out_path: Path) -> None:
    if not coeff_history:
        return
    steps = [d["step"] for d in coeff_history]
    cls = [d["cl"] for d in coeff_history]
    cds = [d["cd"] for d in coeff_history]
    cms = [d["cm"] for d in coeff_history]

    plt.figure(figsize=(9, 5), dpi=150)
    plt.plot(steps, cls, label="Cl")
    plt.plot(steps, cds, label="Cd")
    plt.plot(steps, cms, label="Cm")
    plt.xlabel("Step")
    plt.ylabel("Coefficient")
    plt.title("Coefficient Convergence")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_cp_distribution(cp_samples: list[SurfaceSample], out_path: Path) -> None:
    if not cp_samples:
        return
    x = [s.x_over_c for s in cp_samples]
    cp = [s.cp for s in cp_samples]

    plt.figure(figsize=(9, 5), dpi=150)
    plt.plot(x, cp, "k.", ms=2)
    plt.gca().invert_yaxis()
    plt.xlabel("x/c")
    plt.ylabel("Cp")
    plt.title("Surface Pressure Coefficient Distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
