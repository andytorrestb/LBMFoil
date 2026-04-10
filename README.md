# LBMFoil

SPDX-License-Identifier: GPL-3.0-or-later

LBMFoil is a production-oriented 2D Lattice Boltzmann airfoil analysis workflow focused on engineering outputs and reproducibility.

## Current Scope

- YAML-only case definition for single and sweep runs.
- Deterministic run manifests and structured result folders.
- Engineering outputs: Cl, Cd, Cm, L/D, and Cp distribution.
- Machine-readable exports: CSV and JSON.
- Convergence tracking and stop criteria.
- RAM preflight guardrails with graceful failures.
- Headless CLI (no GUI).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run a single case:

```bash
python -m lbmfoil.cli run-case --config configs/single_case.yaml
```

Run a sweep:

```bash
python -m lbmfoil.cli run-sweep --config configs/sweep_case.yaml
```

Dry-run setup checks only:

```bash
python -m lbmfoil.cli run-case --config configs/single_case.yaml --dry-run
```

## Result Structure

Each case creates a timestamped folder in `runtime.output_root` containing:

- `run_manifest.json` (config hash, metadata, preflight)
- `run.log` (diagnostics)
- `summary.json`, `summary.csv`
- `coeff_history.csv`
- `cp_distribution.csv`
- `coeff_history.png`
- `cp_distribution.png`
- `flow_animation.mp4` (optional; enabled via runtime config)

Sweeps also produce `sweep_aggregate.json` at the root output folder.

## Limitations and Assumptions (MVP)

- Numerical and boundary model choices are currently fixed to the baseline cumulant D2Q9 setup.
- Forces are pressure-based from near-wall density-derived pressure; this is a practical MVP estimator, not a high-fidelity stress-integration model.
- Turbulence/closure models are not yet implemented; extension points are scaffolded.
- MP4 export requires `ffmpeg` available to Matplotlib; when unavailable, run continues and logs a warning.

## Flow Animation Runtime Controls

Set under `case.runtime` in YAML:

- `export_flow_animation_mp4`: enable/disable MP4 export
- `animation_sample_interval`: sample every N solver steps
- `animation_max_frames`: cap frame count for memory safety
- `animation_fps`: output video frame rate

## Extension Paths

- Add alternative boundary conditions in `lbmfoil/boundary.py`.
- Add force/moment models in `lbmfoil/forces.py`.
- Add validation benchmarking in `lbmfoil/validation.py`.
- Add geometry complexity in `lbmfoil/geometry.py`.

## License

GNU General Public License v3.0 or later. See `LICENSE`.
