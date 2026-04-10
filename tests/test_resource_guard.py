# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from lbmfoil.configuration import CaseConfig, DomainConfig, FlowConfig, GeometryConfig, NumericalConfig, RuntimeConfig
from lbmfoil.resource_guard import preflight_resource_check


def test_preflight_reports_over_limit() -> None:
    case = CaseConfig(
        case_id="big",
        geometry=GeometryConfig(chord_cells=40),
        flow=FlowConfig(),
        domain=DomainConfig(nx=4000, ny=4000),
        runtime=RuntimeConfig(hard_ram_limit_gb=0.1),
        numerical=NumericalConfig(),
    )
    report = preflight_resource_check(case)
    assert not report.ok
    assert "exceeds" in report.message.lower()


def test_preflight_reports_ok() -> None:
    case = CaseConfig(
        case_id="small",
        geometry=GeometryConfig(chord_cells=30),
        flow=FlowConfig(),
        domain=DomainConfig(nx=200, ny=80),
        runtime=RuntimeConfig(hard_ram_limit_gb=4.0),
        numerical=NumericalConfig(),
    )
    report = preflight_resource_check(case)
    assert report.ok
