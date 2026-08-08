"""Regression tests for numerical-label and processed-cache admission."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import train_model
from config import config
from dataset import NumericalLabelContractError, SatelliteDataset


def _timeline(steps: int = 3) -> list[str]:
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)
    return [
        (start + timedelta(hours=offset)).isoformat().replace("+00:00", "Z")
        for offset in range(steps)
    ]


def _states(steps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    positions = np.zeros((steps, 3), dtype=np.float64)
    positions[:, 0] = 7000.0
    velocities = np.zeros((steps, 3), dtype=np.float64)
    velocities[:, 1] = 7.5
    return positions, velocities


def _absolute_frame() -> pd.DataFrame:
    positions, velocities = _states()
    return pd.DataFrame(
        {
            "timestamps": [_timeline()],
            "positions": [positions],
            "velocities": [velocities],
            "sgp4_positions": [positions.copy()],
            "sgp4_velocities": [velocities.copy()],
            "label_source": ["sgp4_absolute"],
        },
        index=["SAT-1"],
    )


def _legacy_numerical_frame(backend: str = "fake_backend") -> pd.DataFrame:
    baseline_positions, baseline_velocities = _states()
    target_positions = baseline_positions.copy()
    target_positions[:, 0] += 1.0
    return pd.DataFrame(
        {
            "timestamps": [_timeline()],
            "positions": [target_positions],
            "velocities": [baseline_velocities.copy()],
            "sgp4_positions": [baseline_positions],
            "sgp4_velocities": [baseline_velocities],
            "hpop_positions": [target_positions.copy()],
            "hpop_velocities": [baseline_velocities.copy()],
            "numerical_positions": [target_positions.copy()],
            "numerical_velocities": [baseline_velocities.copy()],
            "label_source": ["hpop"],
            "label_quality": ["synthetic_tle_seeded"],
            "propagator_backend": [backend],
            "state_frame": ["GCRS"],
            "baseline_frame": ["GCRS"],
            "time_scale": ["UTC"],
            "state_units": ["km,km/s"],
            "force_model_fingerprint": ["b" * 64],
        },
        index=["SAT-1"],
    )


def _invalid_gmat_frame() -> pd.DataFrame:
    baseline_positions, baseline_velocities = _states()
    target_positions = baseline_positions.copy()
    target_positions[:, 0] += 1.0
    return pd.DataFrame(
        {
            "timestamps": [_timeline()],
            "positions": [target_positions],
            "velocities": [baseline_velocities.copy()],
            "sgp4_positions": [baseline_positions],
            "sgp4_velocities": [baseline_velocities],
            "label_source": ["gmat_tle_experimental"],
            "propagator_backend": ["gmat_r2022a_cli"],
            "label_quality": ["experimental_tle_seeded"],
            "state_frame": ["GCRS"],
            "native_state_frame": ["EarthICRF"],
            "native_residual_frame": ["EarthICRF"],
            "baseline_frame": ["GCRS"],
            "frame_transform": ["invalid-transform"],
            "time_scale": ["UTC"],
            "state_units": ["km,km/s"],
            "force_model_fingerprint": ["a" * 64],
            "sgp4_alignment_max_position_km": [0.01],
            "sgp4_alignment_max_velocity_km_s": [1e-5],
            "alignment_check_is_orbit_truth_validation": [False],
        },
        index=["SAT-1"],
    )


def _configure_three_hour_cache(monkeypatch, *, numerical: bool) -> None:
    monkeypatch.setattr(config, "TOTAL_HOURS", 3)
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 1.0)
    monkeypatch.setattr(config, "USE_HPOP_LABELS", numerical)
    monkeypatch.setattr(config, "AUGMENT_DATA", False)


def _redirect_cache(monkeypatch, tmp_path) -> None:
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(train_model, "CACHE_PATH", tmp_path / "processed.feather")
    monkeypatch.setattr(
        train_model, "CACHE_MANIFEST_PATH", tmp_path / "processed.manifest.json"
    )


def test_gmat_contract_failure_is_not_silently_downgraded(monkeypatch):
    frame = _invalid_gmat_frame()
    monkeypatch.setattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", True)
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 1.0)

    with pytest.raises(NumericalLabelContractError, match="refusing to reinterpret"):
        train_model._resolve_residual_mode(frame)
    with pytest.raises(NumericalLabelContractError, match="refusing to reinterpret"):
        SatelliteDataset(frame, object(), seq_len=1, pred_len=1)


def test_invalid_legacy_numerical_timeline_is_not_downgraded(monkeypatch):
    frame = _legacy_numerical_frame()
    frame.at["SAT-1", "timestamps"] = [
        "2022-01-01T00:00:00Z",
        "2022-01-01T02:00:00Z",
        "2022-01-01T01:00:00Z",
    ]
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 1.0)

    with pytest.raises(NumericalLabelContractError, match="refusing to reinterpret"):
        train_model._resolve_residual_mode(frame)
    with pytest.raises(NumericalLabelContractError, match="refusing to reinterpret"):
        SatelliteDataset(frame, object(), seq_len=1, pred_len=1)


def test_cache_manifest_round_trip_and_tle_digest_rejection(monkeypatch, tmp_path):
    _redirect_cache(monkeypatch, tmp_path)
    _configure_three_hour_cache(monkeypatch, numerical=False)
    frame = _absolute_frame()
    source = {"kind": "celestrak_groups", "groups": ["starlink"], "max_sats": None}
    tle_digest = "1" * 64

    manifest = train_model._build_cache_manifest(frame, source, tle_digest)
    train_model._write_feather_cache(frame, manifest)
    loaded = train_model._load_feather_cache(source, tle_digest)

    assert loaded.index.tolist() == ["SAT-1"]
    stored = json.loads(train_model.CACHE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert stored["input"]["tle_sha256"] == tle_digest
    assert stored["dataset"]["timeline"]["scale"] == "utc"
    assert stored["dataset"]["actual_backends"] == ["sgp4"]
    assert stored["dataset"]["state_contract"]["state_units"] == ["km,km/s"]
    assert len(stored["feather_sha256"]) == 64

    with pytest.raises(train_model.ProcessedCacheValidationError, match="manifest"):
        train_model._load_feather_cache(source, "2" * 64)


def test_cached_numerical_labels_still_run_live_preflight(monkeypatch, tmp_path):
    _redirect_cache(monkeypatch, tmp_path)
    _configure_three_hour_cache(monkeypatch, numerical=True)
    monkeypatch.setattr(config, "HPOP_BACKEND", "fake")
    frame = _legacy_numerical_frame()
    source = {"kind": "celestrak_groups", "groups": ["starlink"], "max_sats": None}
    tle_digest = "3" * 64
    calls = []

    class _FakePropagator:
        backend_name = "fake_backend"

        def validate_tle_label_generation(self, time_points):
            calls.append(time_points)

    monkeypatch.setattr(
        train_model.DataPreprocessor,
        "get_hpop_propagator",
        staticmethod(lambda: _FakePropagator()),
    )
    manifest = train_model._build_cache_manifest(frame, source, tle_digest)
    train_model._write_feather_cache(frame, manifest)

    loaded = train_model._load_feather_cache(source, tle_digest)

    assert len(loaded) == 1
    assert len(calls) == 1
    assert all(value.tzinfo == timezone.utc for value in calls[0])


def test_prepare_data_hashes_current_tle_before_cache_admission(monkeypatch):
    frame = _absolute_frame()
    current_tle = {"SAT-1": ["current-line-1", "current-line-2"]}
    events = []

    class _FakeClient:
        async def fetch_tle_by_group(self, group, max_satellites=None):
            events.append(("fetch", group, max_satellites))
            return "current TLE fixture"

    def _load(source, digest):
        events.append(("load", source, digest))
        assert digest == train_model._tle_sha256(current_tle)
        return frame

    monkeypatch.setattr(train_model, "CelestrakClient", _FakeClient)
    monkeypatch.setattr(
        train_model.TLEParser,
        "parse_tle_string",
        staticmethod(lambda _text: current_tle),
    )
    monkeypatch.setattr(train_model, "_load_feather_cache", _load)

    loaded = asyncio.run(train_model.prepare_data(groups=["starlink"]))

    assert loaded is frame
    assert [event[0] for event in events] == ["fetch", "load"]


def test_prepare_data_rejects_augmentation_of_numerical_labels(
    monkeypatch, tmp_path
):
    tle_path = tmp_path / "input.tle"
    tle_path.write_text("fixture", encoding="utf-8")
    frame = _legacy_numerical_frame()
    monkeypatch.setattr(config, "AUGMENT_DATA", True)
    monkeypatch.setattr(
        train_model.TLEParser,
        "parse_tle_string",
        staticmethod(lambda _text: {"SAT-1": ["line-1", "line-2"]}),
    )
    monkeypatch.setattr(
        train_model.DataPreprocessor,
        "tle_to_eci_sequence",
        staticmethod(lambda _tle: frame),
    )
    monkeypatch.setattr(train_model, "_write_json_cache", lambda _frame: None)

    with pytest.raises(NumericalLabelContractError, match="AUGMENT_DATA"):
        asyncio.run(train_model.prepare_data(tle_file=str(tle_path)))
