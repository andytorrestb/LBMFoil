# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time

import numpy as np

from lbmfoil.boundary import configure_boundaries
from lbmfoil.configuration import CaseConfig
from lbmfoil.forces import AeroCoefficients, SurfaceSample, compute_coefficients_and_cp
from lbmfoil.geometry import build_geometry
from lbmfoil.postprocess import CaseArtifacts, ensure_case_dir, export_case_outputs, write_case_manifest
from lbmfoil.resource_guard import preflight_resource_check
from lbmfoil.visualization import export_flow_animation_mp4


@dataclass(frozen=True)
class CaseRunResult:
    case: CaseConfig
    artifacts: CaseArtifacts
    converged: bool
    completed_steps: int
    stop_reason: str


def _configure_case_logger(case_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"lbmfoil.case.{case_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(case_dir / "run.log", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def _has_converged(history: list[dict[str, float]], window: int, rtol: float) -> bool:
    if len(history) < window:
        return False
    tail = history[-window:]
    cl = np.array([row["cl"] for row in tail], dtype=float)
    cd = np.array([row["cd"] for row in tail], dtype=float)

    cl_rel = float(np.std(cl) / (abs(np.mean(cl)) + 1e-12))
    cd_rel = float(np.std(cd) / (abs(np.mean(cd)) + 1e-12))
    return cl_rel <= rtol and cd_rel <= rtol


def _safe_coeff(value: float) -> float:
    if math.isfinite(value):
        return value
    return float("nan")


def run_case(case: CaseConfig, dry_run: bool = False) -> CaseRunResult:
    case_dir = ensure_case_dir(case.runtime.output_root, case.case_id)
    logger = _configure_case_logger(case_dir)

    estimate = preflight_resource_check(case)
    write_case_manifest(
        case,
        case_dir,
        {
            "preflight": {
                "estimated_memory_gb": estimate.estimated_gb,
                "hard_limit_gb": estimate.limit_gb,
                "ok": estimate.ok,
                "message": estimate.message,
            },
            "dry_run": dry_run,
        },
    )

    if not estimate.ok:
        logger.error(estimate.message)
        raise RuntimeError(estimate.message)

    geometry = build_geometry(case.geometry, case.domain.nx, case.domain.ny, case.flow.angle_of_attack_deg)

    if dry_run:
        logger.info("Dry-run mode: solver execution skipped after successful preflight")
        artifacts = export_case_outputs(
            case=case,
            case_dir=case_dir,
            final_coeffs=AeroCoefficients(cl=0.0, cd=1.0, cm=0.0, l_over_d=0.0),
            coeff_history=[],
            cp_samples=[],
            converged=False,
            completed_steps=0,
            stop_reason="dry_run",
        )
        return CaseRunResult(case=case, artifacts=artifacts, converged=False, completed_steps=0, stop_reason="dry_run")

    from lbmpy.macroscopic_value_kernels import pdf_initialization_assignments
    from lbmpy.relaxationrates import relaxation_rate_from_lattice_viscosity
    from lbmpy.session import (
        LBMConfig,
        LBMOptimisation,
        Method,
        Stencil,
        create_lb_method,
        create_lb_update_rule,
        ps,
    )

    u_inf = case.flow.inlet_velocity
    aoa = math.radians(case.flow.angle_of_attack_deg)
    initial_velocity = (u_inf * math.cos(aoa), u_inf * math.sin(aoa))

    nu = (case.geometry.chord_cells * u_inf) / case.flow.reynolds_number
    omega = relaxation_rate_from_lattice_viscosity(nu)

    stencil = Stencil.D2Q9

    dh = ps.create_data_handling(
        domain_size=(case.domain.nx, case.domain.ny),
        periodicity=(False, False),
    )

    src = dh.add_array("src", values_per_cell=9, alignment=True)
    dh.fill("src", 0.0, ghost_layers=True)

    dst = dh.add_array("dst", values_per_cell=9, alignment=True)
    dh.fill("dst", 0.0, ghost_layers=True)

    vel_field = dh.add_array("velField", values_per_cell=dh.dim, alignment=True)
    dh.fill("velField", 0.0, ghost_layers=True)

    lbm_config = LBMConfig(
        stencil=stencil,
        method=Method.CUMULANT,
        relaxation_rate=omega,
        compressible=case.numerical.compressible,
        output={"velocity": vel_field},
        kernel_type=case.numerical.kernel_type,
    )

    method = create_lb_method(lbm_config=lbm_config)
    init = pdf_initialization_assignments(method, case.flow.rho0, initial_velocity, src.center_vector)

    init_ast = ps.create_kernel(init, target=dh.default_target)
    kernel_init = init_ast.compile()
    dh.run_kernel(kernel_init)

    optimisation = LBMOptimisation(symbolic_field=src, symbolic_temporary_field=dst)
    update = create_lb_update_rule(lb_method=method, lbm_config=lbm_config, lbm_optimisation=optimisation)

    ast_kernel = ps.create_kernel(update, target=dh.default_target, cpu_openmp=True)
    kernel = ast_kernel.compile()

    bh = configure_boundaries(method, dh, "src", initial_velocity, geometry.mask)

    coeff_history: list[dict[str, float]] = []
    cp_samples: list[SurfaceSample] = []
    flow_frames: list[np.ndarray] = []
    final_coeffs = AeroCoefficients(cl=float("nan"), cd=float("nan"), cm=float("nan"), l_over_d=float("nan"))

    start_time = time.monotonic()
    converged = False
    stop_reason = "max_steps"
    completed_steps = 0

    def _single_step() -> None:
        bh()
        dh.run_kernel(kernel)
        dh.swap("src", "dst")

    for _ in range(case.runtime.warmup_steps):
        _single_step()

    for step in range(1, case.runtime.max_steps + 1):
        _single_step()
        completed_steps = step

        if (
            case.runtime.export_flow_animation_mp4
            and step % case.runtime.animation_sample_interval == 0
            and len(flow_frames) < case.runtime.animation_max_frames
        ):
            vel = dh.gather_array("velField")
            vel_mag = np.sqrt(np.sum(np.square(vel), axis=2)).astype(np.float32)
            flow_frames.append(vel_mag)

        if case.runtime.hard_runtime_seconds > 0:
            elapsed = time.monotonic() - start_time
            if elapsed > case.runtime.hard_runtime_seconds:
                stop_reason = "runtime_limit"
                logger.warning("Stopped by runtime hard limit")
                break

        if step % case.runtime.report_interval != 0:
            continue

        pdf = dh.gather_array("src")
        density = np.sum(pdf, axis=2)

        if not np.all(np.isfinite(density)):
            stop_reason = "unstable_density"
            logger.error("Detected non-finite density field; aborting case")
            break

        try:
            coeffs, cp_samples = compute_coefficients_and_cp(
                density=density,
                obstacle_mask=geometry.mask,
                chord=geometry.chord,
                center=geometry.center,
                u_inf=u_inf,
                rho_inf=case.flow.rho0,
            )
        except Exception as exc:
            stop_reason = "force_extraction_failed"
            logger.exception("Force extraction failed: %s", exc)
            break

        final_coeffs = coeffs

        history_row = {
            "step": float(step),
            "cl": _safe_coeff(coeffs.cl),
            "cd": _safe_coeff(coeffs.cd),
            "cm": _safe_coeff(coeffs.cm),
            "l_over_d": _safe_coeff(coeffs.l_over_d),
        }
        coeff_history.append(history_row)

        logger.info(
            "step=%d cl=%.6f cd=%.6f cm=%.6f l/d=%.6f",
            step,
            coeffs.cl,
            coeffs.cd,
            coeffs.cm,
            coeffs.l_over_d,
        )

        if step >= case.runtime.min_steps_before_converged and _has_converged(
            coeff_history,
            case.runtime.convergence_window,
            case.runtime.convergence_rtol,
        ):
            converged = True
            stop_reason = "converged"
            logger.info("Convergence criteria satisfied")
            break

    if case.runtime.export_flow_animation_mp4:
        if not flow_frames:
            vel = dh.gather_array("velField")
            vel_mag = np.sqrt(np.sum(np.square(vel), axis=2)).astype(np.float32)
            flow_frames.append(vel_mag)
        animation_path = case_dir / "flow_animation.mp4"
        ok = export_flow_animation_mp4(
            frames=flow_frames,
            obstacle_mask=geometry.mask,
            out_path=animation_path,
            fps=case.runtime.animation_fps,
        )
        if ok:
            logger.info("Exported flow animation MP4: %s", animation_path)
        else:
            logger.warning("Could not export flow_animation.mp4. Ensure ffmpeg is available.")

    artifacts = export_case_outputs(
        case=case,
        case_dir=case_dir,
        final_coeffs=final_coeffs,
        coeff_history=coeff_history,
        cp_samples=cp_samples,
        converged=converged,
        completed_steps=completed_steps,
        stop_reason=stop_reason,
    )

    return CaseRunResult(
        case=case,
        artifacts=artifacts,
        converged=converged,
        completed_steps=completed_steps,
        stop_reason=stop_reason,
    )
