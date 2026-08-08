# Project: sgp4-fix-v2

## Architecture
LEO Satellite Orbit Prediction System based on dSGP4 / SGP4 analytical propagation + residual learning via OrbitalTransformer (Stage 1 Teacher) and Lightweight Student STGNN (Stage 2 Distillation).

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| 1 | M1: Architecture Scan | Audit data_preprocessing.py, graph_construction.py, model arch, run_two_stage.py | None | IN_PROGRESS |
| 2 | M2: dSGP4 Residual Integration | Connect dSGP4 propagator in DataPreprocessor & PredictionService | M1 | PLANNED |
| 3 | M3: Graph Construction Optimization | Optimize large-scale node graph topology in DistilledSotaDataset & Student STGNN | M1, M2 | PLANNED |
| 4 | M4: E2E Verification & Test Suite | Ensure 100% test pass in test_model_arch.py & run_two_stage.py | M1, M2, M3 | PLANNED |

## Interface Contracts
- Config & Logging: `from config import config, logger` across all files.
- Propagator Interface: `DataPreprocessor` and `PredictionService` accept baseline propagator configuration for dSGP4 / analytical SGP4.
- Dataset & Model: `SatelliteDataset` / `distill_generate.py` auto-detect baseline and residual mode.

## Code Layout
- Root directory: `F:\orbit prediction\sgp4-fix-v2\`
- Scripts / Modules:
  - `config.py`
  - `data_preprocessing.py`
  - `graph_construction.py`
  - `distill_generate.py`
  - `run_two_stage.py`
  - `test_model_arch.py`
  - Additional dataset and model files under project root.
