# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import argparse
import logging

from lbmfoil.batch import run_sweep
from lbmfoil.configuration import SweepRunConfig, load_run_config
from lbmfoil.solver import run_case


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lbmfoil", description="2D airfoil analysis with LBM")
    sub = parser.add_subparsers(dest="command", required=True)

    run_case_p = sub.add_parser("run-case", help="Run one YAML-defined case")
    run_case_p.add_argument("--config", required=True, help="Path to YAML config")
    run_case_p.add_argument("--dry-run", action="store_true", help="Run setup only, skip solver")

    run_sweep_p = sub.add_parser("run-sweep", help="Run YAML-defined parameter sweep")
    run_sweep_p.add_argument("--config", required=True, help="Path to YAML config")
    run_sweep_p.add_argument("--dry-run", action="store_true", help="Run setup only, skip solver")

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    run_cfg = load_run_config(args.config)

    if args.command == "run-case":
        if getattr(run_cfg, "mode", "") != "single":
            raise ValueError("run-case requires mode: single config")
        result = run_case(run_cfg.case, dry_run=args.dry_run)
        print(f"Case completed: {result.case.case_id}")
        print(f"Results: {result.artifacts.case_dir}")
        return 0

    if args.command == "run-sweep":
        if not isinstance(run_cfg, SweepRunConfig):
            raise ValueError("run-sweep requires mode: sweep config")
        result = run_sweep(run_cfg, dry_run=args.dry_run)
        print(f"Sweep completed: {len(result.cases)} cases")
        print(f"Results root: {result.root_dir}")
        return 0

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
