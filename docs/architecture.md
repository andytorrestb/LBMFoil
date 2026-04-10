# Architecture

SPDX-License-Identifier: GPL-3.0-or-later

## Module Map

- `lbmfoil/configuration.py`: typed YAML config loading and validation.
- `lbmfoil/geometry.py`: airfoil generation/loading and obstacle mask creation.
- `lbmfoil/boundary.py`: boundary/domain handling.
- `lbmfoil/solver.py`: solver orchestration, convergence control, diagnostics.
- `lbmfoil/forces.py`: force and coefficient extraction and Cp sampling.
- `lbmfoil/postprocess.py`: export and report artifact generation.
- `lbmfoil/batch.py`: sweep execution and aggregation.
- `lbmfoil/cli.py`: headless CLI entrypoint.
- `lbmfoil/resource_guard.py`: RAM preflight safety checks.
- `lbmfoil/validation.py`: validation-ready comparison hooks.

## Stability and Determinism

- User-facing controls flow through YAML and typed models.
- Case hash is generated from canonical JSON serialization of config.
- No global mutable simulation state.
- Outputs for identical inputs are deterministic, subject to backend threading determinism.

## Future Work Queue

- Additional boundary models.
- Turbulence/closure model options.
- Higher-fidelity force/moment extraction.
- Reference benchmark comparison and CI regression gate.
