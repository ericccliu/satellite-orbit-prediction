"""Focused regressions for residual-label provenance and timeline contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import config
from label_contracts import residual_label_contract


def _states(steps: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    baseline_positions = np.column_stack(
        (7000.0 - np.arange(steps), 10.0 * np.arange(steps), np.zeros(steps))
    )
    baseline_velocities = np.tile([0.0, 7.5, 0.0], (steps, 1))
    return (
        baseline_positions + np.array([0.01, 0.0, 0.0]),
        baseline_velocities.copy(),
        baseline_positions,
        baseline_velocities,
    )


def _legacy_frame(timelines: list[list[object]]) -> pd.DataFrame:
    positions, velocities, baseline_positions, baseline_velocities = _states(
        len(timelines[0])
    )
    rows = len(timelines)
    return pd.DataFrame(
        {
            "positions": [positions.copy() for _ in range(rows)],
            "velocities": [velocities.copy() for _ in range(rows)],
            "sgp4_positions": [baseline_positions.copy() for _ in range(rows)],
            "sgp4_velocities": [baseline_velocities.copy() for _ in range(rows)],
            "timestamps": timelines,
            "label_source": ["hpop"] * rows,
            "label_quality": ["synthetic_tle_seeded"] * rows,
            "propagator_backend": ["simplifiedhpop"] * rows,
            "state_frame": ["GCRS"] * rows,
            "baseline_frame": ["GCRS"] * rows,
            "time_scale": ["UTC"] * rows,
            "state_units": ["km,km/s"] * rows,
            "force_model_fingerprint": ["a" * 64] * rows,
        }
    )


def test_timestamps_are_required_for_residual_labels():
    timeline = pd.date_range("2022-01-01T00:00:00Z", periods=3, freq="6min").tolist()
    frame = _legacy_frame([timeline]).drop(columns="timestamps")

    allowed, reason = residual_label_contract(frame)

    assert not allowed
    assert "timestamps" in reason


@pytest.mark.parametrize(
    ("timeline", "message"),
    [
        (["2022-01-01T00:00:00Z", "not-a-time", "2022-01-01T00:12:00Z"], "parsed as UTC"),
        (["2022-01-01T00:00:00Z", "2022-01-01T00:00:00Z", "2022-01-01T00:12:00Z"], "strictly increasing"),
        (["2022-01-01T00:00:00Z", "2022-01-01T00:05:00Z", "2022-01-01T00:10:00Z"], "UTC cadence"),
    ],
)
def test_invalid_utc_timelines_are_rejected(timeline, message):
    allowed, reason = residual_label_contract(_legacy_frame([timeline]))

    assert not allowed
    assert message in reason


def test_timestamp_count_must_match_state_arrays():
    timeline = pd.date_range("2022-01-01T00:00:00Z", periods=2, freq="6min").tolist()
    frame = _legacy_frame([timeline])
    positions, velocities, baseline_positions, baseline_velocities = _states(3)
    frame.at[0, "positions"] = positions
    frame.at[0, "velocities"] = velocities
    frame.at[0, "sgp4_positions"] = baseline_positions
    frame.at[0, "sgp4_velocities"] = baseline_velocities

    allowed, reason = residual_label_contract(frame)

    assert not allowed
    assert "timestamps length 2" in reason
    assert "state-array length 3" in reason


def test_all_satellites_must_share_exact_utc_timeline():
    first = pd.date_range("2022-01-01T00:00:00Z", periods=3, freq="6min").tolist()
    second = pd.date_range("2022-01-01T00:01:00Z", periods=3, freq="6min").tolist()

    allowed, reason = residual_label_contract(_legacy_frame([first, second]))

    assert not allowed
    assert "timeline differs" in reason
    assert "step 0" in reason


def test_satellite_timelines_with_different_lengths_are_rejected_cleanly():
    first = pd.date_range("2022-01-01T00:00:00Z", periods=3, freq="6min").tolist()
    second = pd.date_range("2022-01-01T00:00:00Z", periods=4, freq="6min").tolist()
    frame = _legacy_frame([first, first])
    positions, velocities, baseline_positions, baseline_velocities = _states(4)
    frame.at[1, "positions"] = positions
    frame.at[1, "velocities"] = velocities
    frame.at[1, "sgp4_positions"] = baseline_positions
    frame.at[1, "sgp4_velocities"] = baseline_velocities
    frame.at[1, "timestamps"] = second

    allowed, reason = residual_label_contract(frame)

    assert not allowed
    assert "timeline length 4" in reason
    assert "length 3" in reason


def test_gmat_precise_rows_allow_multiple_valid_force_model_fingerprints(monkeypatch):
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 0.1)
    timeline = pd.date_range("2022-01-01T00:00:00Z", periods=3, freq="6min").tolist()
    frame = _legacy_frame([timeline, timeline])
    frame["label_source"] = "gmat_precise_state"
    frame["label_quality"] = "validated_precise_state"
    frame["state_frame"] = "GCRS"
    frame["baseline_frame"] = "GCRS"
    frame["time_scale"] = "UTC"
    frame["state_units"] = "km,km/s"
    frame["propagator_backend"] = "gmat_r2022a_cli"
    frame["native_state_frame"] = "EarthICRF"
    frame["precision_source_id"] = ["OD-001", "OD-002"]
    frame["force_model_fingerprint"] = ["a" * 64, "B" * 64]

    assert residual_label_contract(frame) == (True, "ok")
