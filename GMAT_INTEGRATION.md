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

Rows are marked `label_source=gmat_tle_experimental`. The target is computed as `GMAT high - GMAT SPICESGP4` in EarthICRF and differentially anchored to the Skyfield GCRS baseline. This removes the direct frame-implementation offset but is not a rigorous EarthICRF-to-GCRS vector transformation. GMAT stays single-process so Windows spawn cannot lose runtime configuration.

## Precision limits and next validation

The default force model still uses no tides, constant weather, and disables Sun/Moon and SRP unless requested. Before scientific production, update EOP and observed space weather from authoritative sources, characterize spacecraft mass/area/Cd/Cr, test step-size and gravity-degree convergence, and compare against an independent precise ephemeris over representative arcs.

## References

- [GMAT R2026a announcement](https://gmat.atlassian.net/wiki/spaces/GW/blog/2026/04/03/3619389450/Announcing%2BGMAT%2BR2026a%2BRelease)
- [Official GMAT R2026a bundle](https://sourceforge.net/projects/gmat/files/GMAT/GMAT-R2026a/)
- [Vallado et al., Revisiting Spacetrack Report #3](https://celestrak.org/publications/AIAA/2006-6753/)
- [IERS Earth-orientation data](https://datacenter.iers.org/eop.php)
- [IERS Bulletin C 72](https://datacenter.iers.org/data/html/bulletinc-072.html)
- [CelesTrak EOP and space-weather formats](https://celestrak.org/SpaceData/)
