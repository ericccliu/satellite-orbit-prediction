# Reproducible Benchmark Notes

## OneWeb GMAT-surrogate experiment (2026-08-09)

This benchmark tests whether a causal residual model can approximate the
difference between SGP4 and the configured GMAT R2026a numerical propagator.
It is **not** an orbit-accuracy result: TLE-seeded GMAT output is synthetic and
is not independent precision truth.

The frozen input contained eight OneWeb spacecraft (`0006`, `0007`, `0008`,
`0010`, `0011`, `0012`, `0013`, and `0017`). Each trajectory covered 12 hours
at 0.1-hour cadence. Models used six history steps and 24 forecast steps
(2.4 hours), satellite-disjoint stratification with seed 42, and 91 complete
windows per split. Training satellites were `0008`, `0010`, `0017`, `0006`,
and `0011`; validation satellites were `0012`, `0013`, and `0007`. CUDA
training used deterministic algorithms with flash and memory-efficient SDPA
disabled and math SDPA enabled.

| Method | Epochs | Position RMS (km) | Velocity RMS (km/s) | Skill vs SGP4 |
|---|---:|---:|---:|---:|
| Ridge on causal SGP4 history (alpha=1) | — | 8.277135 | 0.00787759 | +2.2049% |
| SatelliteSTGNN | 30 | 8.431937 | 0.00809700 | +0.3759% |
| OrbitalTransformer | 30 | 8.457792 | 0.00804653 | +0.0704% |
| Training-set mean residual | — | 8.463387 | 0.00805572 | +0.0043% |
| SGP4 (zero correction) | — | 8.463749 | 0.00805572 | 0% |

Ridge improved the aggregate metric at every forecast lead, but not every
spacecraft: position RMS changed from 2.604 to 0.745 km for `0007`, 14.413 to
14.182 km for `0013`, and 0.620 to 1.965 km for `0012`. STGNN also worsened
`0012` (0.620 to 0.664 km), and its aggregate velocity RMS was worse than
SGP4. Positive aggregate skill therefore does not justify unconditional
deployment. Positive Ridge regularization was stable over alpha 0.1–100
(about +2.2% skill), while the unregularized solution degraded to 10.075 km.

## Seven-constellation GMAT-surrogate experiment (2026-08-09)

The expanded run used the validated local CelesTrak snapshot
`20260809T020346Z`. `prepare_tle_benchmark.py` selected three spacecraft from
each of OneWeb, Iridium NEXT, Globalstar, ORBCOMM, Kuiper, Qianfan, and
Hulianwang. Selection was restricted to TLEs no more than 72 hours old and to
the median-altitude operational shell, then maximized circular RAAN separation.
The fixed propagation start was `2026-08-09T02:15:00Z`.

All 21 spacecraft completed 60 samples over six hours at 0.1-hour cadence.
The causal contract used six history steps, 18 forecast steps (108 minutes),
and complete horizons only. Each constellation contributed two whole training
spacecraft and one whole validation spacecraft, producing 37 windows per
split. GMAT used R2026a, 70x70 EGM96, NRLMSISE-00, constant weather, RK89, and
no Sun/Moon or SRP. These remain TLE-seeded synthetic labels, not orbit truth.

| Method | Position RMS (km) | Skill vs SGP4 |
|---|---:|---:|
| SGP4 (zero correction) | 7.242594 | 0% |
| OrbitalTransformer, 60 epochs | 7.250960 | -0.1155% |
| Training-set mean residual | 7.254122 | -0.1592% |
| OrbitalTransformer, 30 epochs | 7.257819 | -0.2102% |
| Constellation-conditioned mean | 7.290937 | -0.6675% |
| SatelliteSTGNN, 30-epoch budget | 7.351481 | -1.5034% |
| Global Ridge (alpha=1) | 8.557010 | -18.1484% |
| Constellation-conditioned Ridge | 11.575327 | -59.8219% |

The 60-epoch Transformer did learn a small short-lead correction on the 37
origins that support the full horizon: skill was +0.6795%, +0.5910%, and
+0.3256% over the first 6, 18, and 36 minutes, respectively. It crossed below
zero by 72 minutes (-0.1225%). At the full horizon it improved only the held-out
ORBCOMM spacecraft (+0.1335%); the other six held-out spacecraft degraded.
Increasing the training budget therefore narrowed but did not remove negative
transfer. A separately trained 36-minute model also failed on its own larger
49-origin validation set (7.700506 km versus 7.235442 km for SGP4), so its
result is not evidence that a shorter decoder alone solves the problem.

There were three force-model fingerprints: the existing name heuristic applied
dedicated mass/area assumptions to OneWeb and Iridium, while the other five
constellations shared the generic default. The current six-state model input
does not expose TLE B*, orbital elements, or those ballistic assumptions. This
is a likely source of heterogeneous negative transfer and must be addressed
before scaling this mixed-constellation experiment further. Group-conditioned
Ridge also overfit with only two training spacecraft per group.

Audit hashes:

- selected TLE: `931E2989BC63D5A987B916312C56B826A530D6DD41B92C9BB93D6142642EDD1B`
- selection manifest: `08478F82ED12C7893B4039B5E96980B485B1CF167CFD96D46A3266917CA5739A`
- frozen processed data: `40BCC102B43E4A12E99137CF90DDA77B6BA5022FE816175E25821DDECFDAEA6C`
- 30-epoch Transformer: `4D5E38AFF841E56CA47AB1CB2D7B5E64368E91C097453A45717A1A75249A1D55`
- 60-epoch Transformer: `2BA0D5E2EA1E54C8986D601B66EDB7974A31012D115B2488A7B673A31F81D073`
- STGNN: `2E6E1D78724E70209ECE71C198346BAB5E47F0686C9F9FC65FF9CA9B69B4B019`
- comparison JSON: `D41390B0667596E705F988504ECB8DD0C89FD1D6995AD80DBE117C961EB07498`

## Reproduction and audit

Use `--full-horizon-only` when training all compared checkpoints, then run
`compare_baselines.py` with repeatable `--checkpoint NAME=PATH` arguments.
Generate labels separately with `--prepare-only --processed-output PATH`, then
make every model reload that exact file through `--data-file PATH`. For a
multi-constellation subset, prefix TLE names with `group::satellite` and train
with `--split-group-column constellation_id`. The comparison JSON contains
global, forecast-prefix, per-lead, per-constellation, and per-satellite metrics
plus input/checkpoint hashes. The OneWeb run used:

- TLE SHA-256: `07DB164429643E09C3B036D702CF61A50AAC5C3B577B8943FB30975EF3C6141B`
- processed-data SHA-256: `EBABA5E76736F3FCAFF9AAD677D754FD858974A6890827A247C34F0CB485FACE`
- Transformer checkpoint SHA-256: `9F766FAF60671A2CD3B455E1641AF524D71CFD2D88A362F5FB295C883BF35887`
- STGNN checkpoint SHA-256: `BAA25C142568765B1D89CDD9F8ED2FA1830D9C6C50AB344F51448DF79AD6F541`
- comparison SHA-256: `4547857611B2475AC0EB9D72D13C1C8F047ACFE12828ECC69DA5697BF19BAE39`

An independent two-process, two-epoch Transformer repeat produced an exact
match for every state-dict tensor and the same validation RMS. The checkpoint
manifest records the seed, deterministic flags, cuDNN settings, matmul
precision, and enabled CUDA SDPA backends.

Before model promotion, repeat with more satellites, multiple fixed seeds,
orbit-family holdouts, confidence intervals, and an independent OEM/POD/SP3
reference. Do not tune hyperparameters on the reported validation split.
