# GMAT R2026a Integration

## Scope and scientific status

`gmat_propagator.py` uses `gmat-win-R2026a/bin/GmatConsole.exe` as the optional numerical backend. The configured model supports EGM96 harmonics, Sun/Moon point masses, drag, SRP, relativity, and adaptive integration. R2026a publicly includes `NRLMSISE00`; the project now selects it by default.

GMAT does **not** turn a TLE into precision truth. TLEs contain SGP4-compatible mean elements, not independently estimated osculating states. TLE-seeded GMAT remains an explicitly gated sensitivity/surrogate experiment. Precision labels require validated POD/OEM/SP3/CPF data or an independently determined initial state.

## Installation and data audit

Run the read-only inventory and focused integration tests:

```powershell
python .\gmat_propagator.py
python -m pytest -q test_gmat_propagator.py
```

The adapter selects `GmatConsole.exe`, validates the startup file and MSISE-00 plugin, hashes physical data files, checks EOP/weather coverage, and requires GMAT success markers plus a complete finite report. Exit code alone is not accepted.

Bundled R2026a data observed on 2026-08-08:

| Input | Bundled coverage | Interpretation |
|---|---|---|
| EOP `eopc04_08.62-now` | 1962-01-01 to 2026-09-14 | Covers the current smoke case; the forecast tail is not equivalent to final observed EOP. |
| CSSI observed weather | 1957-10-01 to 2025-03-20 | Does not provide current observed space weather. |
| Schatten prediction | 2026-03-01 to 2056-03-31 | Can support an explicit prediction-driven experiment. |
| TAI−UTC table | 37 s from 2017-01-01 | Still current per IERS Bulletin C 72. |

Keep `GMAT_REQUIRE_EOP_COVERAGE=True`. With `GMAT_SPACE_WEATHER_MODE="files"`, present-day drag also requires `GMAT_ALLOW_PREDICTED_SPACE_WEATHER=True`; provenance records the exact file hashes. Constant F10.7/F10.7A/Kp mode is reproducible but is not current observed atmospheric forcing.

## Initial R2026a smoke case

The real-binary regression `test_local_r2026a_nrlmsise00_predicted_weather_short_arc` propagates a finite EarthICRF state at 2026-08-08 over 0/60/180 seconds using 70×70 EGM96, NRLMSISE-00, Schatten prediction, Sun/Moon gravity, RK89, and strict EOP coverage. It verifies shape, finite states, motion, version, weather mode, and provenance. This is an integration check, not an orbit-accuracy validation.

## Explicit TLE experiment

`auto` never selects GMAT. TLE experiments require both gates:

```python
config.HPOP_BACKEND = "gmat"
config.USE_HPOP_LABELS = True
config.GMAT_ALLOW_TLE_SEEDED_EXPERIMENT = True
config.ALLOW_EXPERIMENTAL_NUMERICAL_LABELS = True
```

```powershell
python .\train_model.py --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels
```

Rows are marked `label_source=gmat_tle_experimental`. The target is computed as `GMAT high - GMAT SPICESGP4` in EarthICRF and differentially anchored to the Skyfield GCRS baseline. This removes the direct frame-implementation offset but is not a rigorous EarthICRF-to-GCRS vector transformation. GMAT stays single-process so Windows spawn cannot lose runtime configuration. Provenance includes both the force-model fingerprint and its readable gravity/drag/SRP/third-body, mass, area, Cd, and Cr assumptions; do not mix unexplained fingerprints in one training set.

### Small causal training and forecast check

Keep the checkpoint and generated artifacts under `results/` so a smoke run cannot overwrite production models. For comparisons, generate and freeze the dataset first; every candidate must reload the same bytes:

```powershell
python .\train_model.py --tle-file data\smoke.tle --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels --start-time-utc 2026-08-09T02:15:00Z --total-hours 3 --time-step-hours 0.1 --prepare-only --processed-output results\smoke\processed.json
python .\train_model.py --data-file results\smoke\processed.json --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels --seq-len 4 --pred-len 6 --max-epochs 2 --small-model --batch-size 4 --no-amp --full-horizon-only --output-model results\smoke\best.pth
python .\predict_constellation.py --tle-file data\smoke.tle --model residual --model-path results\smoke\best.pth --horizon 6 --total-hours 3 --batch-size 1 --device cpu --output results\smoke\forecast.csv --format csv
```

Training may use explicitly gated GMAT targets, but forecasting constructs only causal SGP4 inputs. The forecast CSV records `reference_source`; when it is `sgp4_absolute`, reported RMS values measure correction magnitude relative to SGP4, not error against truth. For an accuracy check, propagate or load an independent reference at the exact forecast timestamps and report model-versus-reference beside SGP4-versus-reference. A one-satellite short-arc smoke result validates plumbing only and must not be presented as generalization evidence.

For a paired comparison on one frozen processed dataset, train with `--full-horizon-only`, then run `compare_baselines.py` with repeatable `--checkpoint NAME=PATH` arguments. It evaluates SGP4 zero correction, global and constellation-conditioned training means and Ridge regressions, and every supplied neural checkpoint on the same satellite-disjoint validation windows. The JSON hashes all inputs and records global, forecast-prefix, per-lead, per-constellation, and per-satellite metrics plus label-minus-SGP4 difficulty. See [`BENCHMARKS.md`](BENCHMARKS.md) for the current controlled result and its limitations.

## Precision limits and next validation

The default force model still uses no tides, constant weather, and disables Sun/Moon and SRP unless requested. Before scientific production, update EOP and observed space weather from authoritative sources, characterize spacecraft mass/area/Cd/Cr, test step-size and gravity-degree convergence, and compare against an independent precise ephemeris over representative arcs.

## References

- [GMAT R2026a announcement](https://gmat.atlassian.net/wiki/spaces/GW/blog/2026/04/03/3619389450/Announcing%2BGMAT%2BR2026a%2BRelease)
- [Official GMAT R2026a bundle](https://sourceforge.net/projects/gmat/files/GMAT/GMAT-R2026a/)
- [Vallado et al., Revisiting Spacetrack Report #3](https://celestrak.org/publications/AIAA/2006-6753/)
- [IERS Earth-orientation data](https://datacenter.iers.org/eop.php)
- [IERS Bulletin C 72](https://datacenter.iers.org/data/html/bulletinc-072.html)
- [CelesTrak EOP and space-weather formats](https://celestrak.org/SpaceData/)
