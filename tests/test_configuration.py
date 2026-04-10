# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

from lbmfoil.configuration import SweepRunConfig, load_run_config


def test_single_config_loads() -> None:
    cfg = load_run_config(Path("configs/single_case.yaml"))
    assert cfg.mode == "single"
    assert cfg.case.case_id
    assert cfg.case.geometry.kind in {"naca4", "dat"}


def test_sweep_config_loads() -> None:
    cfg = load_run_config(Path("configs/sweep_case.yaml"))
    assert isinstance(cfg, SweepRunConfig)
    assert "flow.angle_of_attack_deg" in cfg.sweep.parameters
