# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def test_smoke_run_case_dry(tmp_path: Path) -> None:
    cfg = tmp_path / "single.yaml"
    cfg.write_text(
        """
mode: single
case:
  case_id: smoke_single
  geometry:
    kind: naca4
    naca_code: \"0012\"
    chord_cells: 20
  flow:
    reynolds_number: 20000
    inlet_velocity: 0.03
    angle_of_attack_deg: 2.0
    rho0: 1.0
  domain:
    nx: 100
    ny: 40
  runtime:
    max_steps: 100
    report_interval: 20
    convergence_window: 4
    min_steps_before_converged: 40
    hard_ram_limit_gb: 2.0
    output_root: \""" + str(tmp_path / "results") + """
""",
        encoding="utf-8",
    )

    result = _run([sys.executable, "-m", "lbmfoil.cli", "run-case", "--config", str(cfg), "--dry-run"])
    assert result.returncode == 0, result.stderr


def test_smoke_run_sweep_dry(tmp_path: Path) -> None:
    cfg = tmp_path / "sweep.yaml"
    cfg.write_text(
        """
mode: sweep
base_case:
  case_id: smoke_sweep
  geometry:
    kind: naca4
    naca_code: \"0012\"
    chord_cells: 20
  flow:
    reynolds_number: 20000
    inlet_velocity: 0.03
    angle_of_attack_deg: 0.0
    rho0: 1.0
  domain:
    nx: 100
    ny: 40
  runtime:
    max_steps: 100
    report_interval: 20
    convergence_window: 4
    min_steps_before_converged: 40
    hard_ram_limit_gb: 2.0
    output_root: \""" + str(tmp_path / "results") + """
sweep:
  parameters:
    flow.angle_of_attack_deg: [0.0, 2.0]
""",
        encoding="utf-8",
    )

    result = _run([sys.executable, "-m", "lbmfoil.cli", "run-sweep", "--config", str(cfg), "--dry-run"])
    assert result.returncode == 0, result.stderr
