# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import copy
import json
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when configuration is missing required values or invalid."""


@dataclass(frozen=True)
class GeometryConfig:
    kind: str = "naca4"
    naca_code: str = "0012"
    dat_path: str | None = None
    chord_cells: int = 30
    points: int = 300
    center_x_fraction: float = 1.0 / 3.0
    center_y_fraction: float = 0.5
    angle_offset_deg: float = 0.0


@dataclass(frozen=True)
class FlowConfig:
    reynolds_number: float = 100000.0
    inlet_velocity: float = 0.05
    angle_of_attack_deg: float = 0.0
    rho0: float = 1.0


@dataclass(frozen=True)
class DomainConfig:
    nx: int = 360
    ny: int = 120


@dataclass(frozen=True)
class RuntimeConfig:
    max_steps: int = 50000
    warmup_steps: int = 0
    report_interval: int = 200
    convergence_window: int = 12
    convergence_rtol: float = 0.01
    min_steps_before_converged: int = 5000
    hard_ram_limit_gb: float = 4.0
    hard_runtime_seconds: int = 0
    output_root: str = "results"
    export_flow_animation_mp4: bool = False
    animation_sample_interval: int = 200
    animation_max_frames: int = 300
    animation_fps: int = 20


@dataclass(frozen=True)
class NumericalConfig:
    method: str = "CUMULANT"
    stencil: str = "D2Q9"
    compressible: bool = True
    kernel_type: str = "stream_pull_collide"


@dataclass(frozen=True)
class CaseConfig:
    case_id: str
    geometry: GeometryConfig
    flow: FlowConfig
    domain: DomainConfig
    runtime: RuntimeConfig
    numerical: NumericalConfig


@dataclass(frozen=True)
class SweepDefinition:
    parameters: dict[str, list[Any]]


@dataclass(frozen=True)
class SingleRunConfig:
    mode: str
    case: CaseConfig


@dataclass(frozen=True)
class SweepRunConfig:
    mode: str
    base_case: CaseConfig
    sweep: SweepDefinition


RunConfig = SingleRunConfig | SweepRunConfig


def _require_fields(raw: dict[str, Any], fields: list[str], where: str) -> None:
    for field in fields:
        if field not in raw:
            raise ConfigError(f"Missing field '{field}' in {where}")


def _validate_case(case: CaseConfig) -> None:
    if case.domain.nx <= 0 or case.domain.ny <= 0:
        raise ConfigError("Domain sizes must be positive")
    if case.geometry.chord_cells <= 2:
        raise ConfigError("geometry.chord_cells must be > 2")
    if case.flow.reynolds_number <= 0:
        raise ConfigError("flow.reynolds_number must be positive")
    if case.flow.inlet_velocity <= 0:
        raise ConfigError("flow.inlet_velocity must be positive")
    if case.runtime.max_steps <= 0:
        raise ConfigError("runtime.max_steps must be positive")
    if case.runtime.report_interval <= 0:
        raise ConfigError("runtime.report_interval must be positive")
    if case.runtime.convergence_window <= 2:
        raise ConfigError("runtime.convergence_window must be > 2")
    if case.runtime.hard_ram_limit_gb <= 0:
        raise ConfigError("runtime.hard_ram_limit_gb must be positive")
    if case.runtime.animation_sample_interval <= 0:
        raise ConfigError("runtime.animation_sample_interval must be positive")
    if case.runtime.animation_max_frames <= 0:
        raise ConfigError("runtime.animation_max_frames must be positive")
    if case.runtime.animation_fps <= 0:
        raise ConfigError("runtime.animation_fps must be positive")


def case_from_dict(raw: dict[str, Any]) -> CaseConfig:
    _require_fields(raw, ["case_id"], "case")

    geometry = GeometryConfig(**raw.get("geometry", {}))
    flow = FlowConfig(**raw.get("flow", {}))
    domain = DomainConfig(**raw.get("domain", {}))
    runtime = RuntimeConfig(**raw.get("runtime", {}))
    numerical = NumericalConfig(**raw.get("numerical", {}))

    case = CaseConfig(
        case_id=str(raw["case_id"]),
        geometry=geometry,
        flow=flow,
        domain=domain,
        runtime=runtime,
        numerical=numerical,
    )
    _validate_case(case)
    return case


def load_run_config(config_path: str | Path) -> RunConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ConfigError("Top-level YAML must be a mapping")

    mode = str(raw.get("mode", "single")).lower()
    if mode == "single":
        _require_fields(raw, ["case"], "single mode")
        return SingleRunConfig(mode="single", case=case_from_dict(raw["case"]))

    if mode == "sweep":
        _require_fields(raw, ["base_case", "sweep"], "sweep mode")
        sweep_raw = raw["sweep"]
        if not isinstance(sweep_raw, dict) or "parameters" not in sweep_raw:
            raise ConfigError("sweep must contain 'parameters' map")
        params = sweep_raw["parameters"]
        if not isinstance(params, dict) or not params:
            raise ConfigError("sweep.parameters must be a non-empty map")
        for key, values in params.items():
            if not isinstance(values, list) or len(values) == 0:
                raise ConfigError(f"sweep parameter '{key}' must be a non-empty list")

        return SweepRunConfig(
            mode="sweep",
            base_case=case_from_dict(raw["base_case"]),
            sweep=SweepDefinition(parameters=params),
        )

    raise ConfigError("mode must be one of: single, sweep")


def case_to_dict(case: CaseConfig) -> dict[str, Any]:
    return asdict(case)


def canonical_case_hash(case: CaseConfig) -> str:
    payload = json.dumps(case_to_dict(case), sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def apply_override(case: CaseConfig, dotted_path: str, value: Any) -> CaseConfig:
    mutable = copy.deepcopy(case_to_dict(case))
    keys = dotted_path.split(".")
    cursor: dict[str, Any] = mutable
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            raise ConfigError(f"Cannot override unknown path '{dotted_path}'")
        cursor = cursor[key]
    leaf = keys[-1]
    if leaf not in cursor:
        raise ConfigError(f"Cannot override unknown path '{dotted_path}'")
    cursor[leaf] = value
    return case_from_dict(mutable)
