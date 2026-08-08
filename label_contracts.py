"""Shared provenance and array checks for residual-training labels."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from config import config


GMAT_TLE_EXPERIMENTAL_SOURCE = "gmat_tle_experimental"
_LEGACY_ALLOWED_SOURCES = {"hpop"}
_PRECISE_ALLOWED_SOURCES = {"gmat_precise_state", "precise_ephemeris"}
_GMAT_BACKENDS = {"gmat_cli", "gmat_r2022a_cli"}


def _are_sha256_digests(values: set[str]) -> bool:
    """Return whether every value is a non-empty SHA-256 hexadecimal digest."""

    return bool(values) and "" not in values and all(
        len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
        for value in values
    )


def residual_label_contract(frame: pd.DataFrame) -> Tuple[bool, str]:
    """Validate whether a frame may be interpreted as target-minus-SGP4 data.

    Legacy ``hpop`` rows remain compatible, but new GMAT rows need explicit
    provenance.  TLE-seeded GMAT output is opt-in and remains marked
    experimental even when it is used to train a propagator surrogate.
    """

    required = {
        "positions",
        "velocities",
        "sgp4_positions",
        "sgp4_velocities",
        "timestamps",
        "label_source",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        return False, f"missing residual-label columns: {missing}"
    if frame.empty:
        return False, "residual-label frame is empty"

    sources = frame["label_source"].fillna("").astype(str).str.strip().str.lower()
    unique_sources = set(sources.tolist())
    if "" in unique_sources or len(unique_sources) != 1:
        return False, f"label_source must be one non-empty uniform value, got {unique_sources}"
    source = next(iter(unique_sources))

    if source in _LEGACY_ALLOWED_SOURCES:
        required_metadata = {
            "label_quality": "synthetic_tle_seeded",
            "state_frame": "gcrs",
            "baseline_frame": "gcrs",
            "time_scale": "utc",
            "state_units": "km,km/s",
        }
        for column, expected in required_metadata.items():
            if column not in frame.columns:
                return False, f"synthetic HPOP labels require {column} metadata"
            values = set(
                frame[column].fillna("").astype(str).str.strip().str.lower().tolist()
            )
            if values != {expected}:
                return False, f"synthetic HPOP {column} must be {expected!r}, got {values}"
        if "propagator_backend" not in frame.columns or bool(
            (frame["propagator_backend"].fillna("").astype(str).str.strip() == "").any()
        ):
            return False, "every synthetic HPOP row requires propagator_backend metadata"
        fingerprints = set(
            frame.get("force_model_fingerprint", pd.Series(dtype=str))
            .fillna("")
            .astype(str)
            .str.strip()
            .tolist()
        )
        if not _are_sha256_digests(fingerprints):
            return False, (
                "every synthetic HPOP force_model_fingerprint must be a "
                "64-character hex digest"
            )
    elif source in _PRECISE_ALLOWED_SOURCES:
        expected_quality = (
            "validated_precise_state"
            if source == "gmat_precise_state"
            else "validated_precise_ephemeris"
        )
        required_metadata = {
            "label_quality": expected_quality,
            "state_frame": "gcrs",
            "baseline_frame": "gcrs",
            "time_scale": "utc",
            "state_units": "km,km/s",
        }
        if source == "gmat_precise_state":
            required_metadata.update({"native_state_frame": "earthicrf"})
        for column, expected in required_metadata.items():
            if column not in frame.columns:
                return False, f"precise labels require {column} metadata"
            values = set(
                frame[column].fillna("").astype(str).str.strip().str.lower().tolist()
            )
            if values != {expected}:
                return False, f"precise {column} must be {expected!r}, got {values}"
        if source == "gmat_precise_state":
            backends = set(
                frame.get("propagator_backend", pd.Series(dtype=str))
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .tolist()
            )
            if len(backends) != 1 or not backends.issubset(_GMAT_BACKENDS):
                return False, f"precise propagator_backend must be a GMAT CLI backend, got {backends}"
        if "precision_source_id" not in frame.columns:
            return False, "precise labels require precision_source_id metadata"
        source_ids = frame["precision_source_id"].fillna("").astype(str).str.strip()
        if bool((source_ids == "").any()):
            return False, "every precise-label row needs a non-empty precision_source_id"
        if source == "gmat_precise_state":
            fingerprints = set(
                frame.get("force_model_fingerprint", pd.Series(dtype=str))
                .fillna("")
                .astype(str)
                .str.strip()
                .tolist()
            )
            if not _are_sha256_digests(fingerprints):
                return False, (
                    "every GMAT precise-state force_model_fingerprint must be a "
                    "64-character hex digest"
                )
    elif source == GMAT_TLE_EXPERIMENTAL_SOURCE:
        if not bool(getattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", False)):
            return False, (
                "GMAT TLE-seeded labels require the explicit generation/consumption "
                "gate GMAT_ALLOW_TLE_SEEDED_EXPERIMENT=True"
            )
        if not bool(getattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", False)):
            return False, (
                "GMAT TLE-seeded labels are experimental and require "
                "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS=True"
            )
        required_metadata = {
            "label_quality": "experimental_tle_seeded",
            "state_frame": "gcrs",
            "native_state_frame": "earthicrf",
            "native_residual_frame": "earthicrf",
            "baseline_frame": "gcrs",
            "frame_transform": (
                "differential_coregistration:"
                "skyfield_gcrs_sgp4_plus_gmat_earthicrf_high_minus_gmat_spicesgp4"
            ),
            "time_scale": "utc",
            "state_units": "km,km/s",
        }
        for column, expected in required_metadata.items():
            if column not in frame.columns:
                return False, f"GMAT experimental labels require {column} metadata"
            values = set(
                frame[column].fillna("").astype(str).str.strip().str.lower().tolist()
            )
            if values != {expected}:
                return False, f"GMAT {column} must be {expected!r}, got {values}"
        backends = set(
            frame.get("propagator_backend", pd.Series(dtype=str))
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .tolist()
        )
        if len(backends) != 1 or not backends.issubset(_GMAT_BACKENDS):
            return False, f"GMAT propagator_backend must be a GMAT CLI backend, got {backends}"
        if "force_model_fingerprint" not in frame.columns:
            return False, "GMAT labels require a force_model_fingerprint"
        fingerprints = set(
            frame["force_model_fingerprint"].fillna("").astype(str).str.strip().tolist()
        )
        if not _are_sha256_digests(fingerprints):
            return False, "every GMAT force-model fingerprint must be a 64-character hex digest"
        for column, tolerance_name, default in (
            (
                "sgp4_alignment_max_position_km",
                "GMAT_SGP4_POSITION_TOLERANCE_KM",
                0.1,
            ),
            (
                "sgp4_alignment_max_velocity_km_s",
                "GMAT_SGP4_VELOCITY_TOLERANCE_KM_S",
                1e-4,
            ),
        ):
            if column not in frame.columns:
                return False, f"GMAT labels require {column} diagnostics"
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            tolerance = float(getattr(config, tolerance_name, default))
            if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > tolerance):
                return False, f"GMAT {column} exceeds its configured tolerance"
        truth_flag = "alignment_check_is_orbit_truth_validation"
        if truth_flag not in frame.columns or any(
            value is not False and value != 0
            for value in frame[truth_flag].tolist()
        ):
            return False, "GMAT alignment check must not be represented as orbit-truth validation"
    else:
        return False, f"unsupported residual label_source={source!r}"

    any_nontrivial_position_residual = False
    tolerance = float(getattr(config, "BASELINE_POS_TOL_KM", 1e-6))
    expected_cadence_seconds = float(getattr(config, "TIME_STEP_HOURS", 0.0)) * 3600.0
    if not np.isfinite(expected_cadence_seconds) or expected_cadence_seconds <= 0:
        return False, (
            "config.TIME_STEP_HOURS must define a finite positive residual-label "
            f"cadence, got {getattr(config, 'TIME_STEP_HOURS', None)!r}"
        )
    # Millisecond accuracy is tighter than the timestamp precision emitted by
    # the preprocessing pipeline while tolerating harmless serialization noise.
    cadence_tolerance_seconds = max(1e-3, expected_cadence_seconds * 1e-6)
    reference_timeline_ns = None
    reference_row_index = None
    for row_index, row in frame.iterrows():
        arrays = {}
        for column in ("positions", "velocities", "sgp4_positions", "sgp4_velocities"):
            try:
                value = np.asarray(row[column], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                return False, f"row {row_index!r} column {column} is not numeric: {exc}"
            if value.ndim != 2 or value.shape[1:] != (3,):
                return False, (
                    f"row {row_index!r} column {column} must have shape [T,3], "
                    f"got {value.shape}"
                )
            if not np.isfinite(value).all():
                return False, f"row {row_index!r} column {column} contains non-finite values"
            arrays[column] = value
        target_shape = arrays["positions"].shape
        if any(value.shape != target_shape for value in arrays.values()):
            return False, f"row {row_index!r} target/baseline shapes do not match"
        if target_shape[0] == 0:
            return False, f"row {row_index!r} has no timesteps"

        raw_timestamps = row["timestamps"]
        if isinstance(raw_timestamps, (str, bytes)) or raw_timestamps is None:
            return False, (
                f"row {row_index!r} timestamps must be a sequence with "
                f"{target_shape[0]} UTC instants"
            )
        try:
            parsed_timestamps = pd.to_datetime(
                raw_timestamps,
                errors="raise",
                utc=True,
            )
            timeline = pd.DatetimeIndex(parsed_timestamps)
        except (TypeError, ValueError, OverflowError) as exc:
            return False, (
                f"row {row_index!r} timestamps cannot be parsed as UTC: {exc}"
            )
        if len(timeline) != target_shape[0]:
            return False, (
                f"row {row_index!r} timestamps length {len(timeline)} does not match "
                f"state-array length {target_shape[0]}"
            )
        if timeline.hasnans:
            return False, f"row {row_index!r} timestamps contain NaT values"

        timeline_ns = timeline.asi8
        cadence_ns = np.diff(timeline_ns)
        if np.any(cadence_ns <= 0):
            failing_step = int(np.flatnonzero(cadence_ns <= 0)[0])
            return False, (
                f"row {row_index!r} timestamps must be strictly increasing in UTC; "
                f"steps {failing_step} and {failing_step + 1} are not increasing"
            )
        if cadence_ns.size:
            cadence_seconds = cadence_ns.astype(np.float64) / 1e9
            cadence_error = np.abs(cadence_seconds - expected_cadence_seconds)
            if np.any(cadence_error > cadence_tolerance_seconds):
                failing_step = int(
                    np.flatnonzero(cadence_error > cadence_tolerance_seconds)[0]
                )
                return False, (
                    f"row {row_index!r} UTC cadence at steps {failing_step}->"
                    f"{failing_step + 1} is {cadence_seconds[failing_step]:.9g}s; "
                    f"expected {expected_cadence_seconds:.9g}s +/- "
                    f"{cadence_tolerance_seconds:.3g}s from config.TIME_STEP_HOURS"
                )

        if reference_timeline_ns is None:
            reference_timeline_ns = timeline_ns.copy()
            reference_row_index = row_index
        elif not np.array_equal(timeline_ns, reference_timeline_ns):
            if len(timeline_ns) != len(reference_timeline_ns):
                return False, (
                    f"row {row_index!r} UTC timeline length {len(timeline_ns)} differs "
                    f"from row {reference_row_index!r} length "
                    f"{len(reference_timeline_ns)}; all satellites must use exactly "
                    "the same timeline"
                )
            mismatch = np.flatnonzero(timeline_ns != reference_timeline_ns)
            first_mismatch = int(mismatch[0]) if mismatch.size else 0
            return False, (
                f"row {row_index!r} UTC timeline differs from row "
                f"{reference_row_index!r} at step {first_mismatch}; all satellites "
                "must use exactly the same timeline"
            )

        difference = np.linalg.norm(
            arrays["positions"] - arrays["sgp4_positions"], axis=-1
        )
        any_nontrivial_position_residual |= bool(np.any(difference > tolerance))

    if not any_nontrivial_position_residual:
        return False, "all numerical targets are indistinguishable from their SGP4 baselines"
    return True, "ok"
