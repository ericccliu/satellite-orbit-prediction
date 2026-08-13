"""Focused contract tests for teacher-model inference."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from config import config
from graph_construction import SatelliteGraphBuilder
from prediction_service import SatellitePredictionService


class _FixedHorizonModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_proj = nn.Linear(6, 4)
        self.edge_attr_dim = 7
        self.seq_len = 2
        self.pred_len = 4
        self.calls = 0

    def forward(self, x, edge_index_seq, edge_attr_seq, node_mask):
        self.calls += 1
        return torch.ones(x.shape[0], self.pred_len, x.shape[2], 6, device=x.device)


def _service_with_fixed_model() -> SatellitePredictionService:
    service = SatellitePredictionService([], graph_builder=object(), device="cpu")
    model = _FixedHorizonModel()
    service._model = model
    service._model_seq_len = model.seq_len
    service._model_pred_len = model.pred_len
    service._expected_input_dim = model.input_proj.in_features
    service._expected_edge_attr_dim = model.edge_attr_dim
    return service


def _batch(*, input_dim: int = 6, edge_dim: int = 7, baseline_horizon: int = 4) -> dict:
    edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    edge_attr = torch.zeros(1, edge_dim)
    return {
        "input_features": torch.zeros(1, 2, 1, input_dim),
        "node_mask": torch.ones(1, 1, dtype=torch.bool),
        "edge_index_seq": [(edge_index,), (edge_index,)],
        "edge_attr_seq": [(edge_attr,), (edge_attr,)],
        "baseline_target_features": torch.zeros(1, baseline_horizon, 1, 6),
    }


def test_short_horizon_is_an_explicit_safe_prefix() -> None:
    service = _service_with_fixed_model()

    preds, baseline = service._forward_batch(_batch(baseline_horizon=2), requested_horizon=2)

    assert service._model.calls == 1
    assert preds.shape == (1, 2, 1, 6)
    assert baseline is not None and baseline.shape == (1, 2, 1, 6)


def test_horizon_larger_than_checkpoint_is_rejected() -> None:
    service = _service_with_fixed_model()

    with pytest.raises(ValueError, match="固定 pred_len"):
        service._resolve_prediction_horizon(5)


def test_input_and_edge_widths_are_never_silently_aligned() -> None:
    service = _service_with_fixed_model()

    with pytest.raises(ValueError, match="输入特征维度"):
        service._forward_batch(_batch(input_dim=5), requested_horizon=2)
    with pytest.raises(ValueError, match="边特征维度"):
        service._forward_batch(_batch(edge_dim=6), requested_horizon=2)


def test_partial_checkpoint_cannot_omit_forward_critical_weights() -> None:
    service = _service_with_fixed_model()
    current_state = {
        "input_proj.weight": torch.zeros(4, 6),
        "output_layer.weight": torch.zeros(6, 4),
    }
    report = service._analyze_checkpoint_compatibility(
        {"input_proj.weight": torch.zeros(4, 6)}, current_state
    )

    with pytest.raises(RuntimeError, match="推理关键权重"):
        service._validate_checkpoint_compatibility(report, current_state, "fake.pth")


def test_checkpoint_normalization_scales_are_authoritative() -> None:
    service = _service_with_fixed_model()
    service._normalization_contract = {
        "enabled": True,
        "representation": "residual",
        "position_scale_km": 12.5,
        "velocity_scale_km_s": 0.03,
    }
    service._inference_config = {"RESIDUAL_LEARNING": True}
    original = (
        config.SCALE.NORMALIZE_STATE,
        config.SCALE.POS_RESIDUAL_STD,
        config.SCALE.VEL_RESIDUAL_STD,
    )

    with service._inference_config_context():
        assert config.SCALE.NORMALIZE_STATE is True
        assert config.SCALE.POS_RESIDUAL_STD == 12.5
        assert config.SCALE.VEL_RESIDUAL_STD == 0.03
        dataset = SimpleNamespace(
            data_representation="residual",
            normalize_state=True,
            position_scale=12.5,
            velocity_scale=0.03,
        )
        assert service._state_scales_for_dataset(dataset) == (12.5, 0.03)

    assert (
        config.SCALE.NORMALIZE_STATE,
        config.SCALE.POS_RESIDUAL_STD,
        config.SCALE.VEL_RESIDUAL_STD,
    ) == original
    mismatched_dataset = SimpleNamespace(
        data_representation="residual",
        normalize_state=True,
        position_scale=99.0,
        velocity_scale=0.03,
    )
    with pytest.raises(RuntimeError, match="position scale"):
        service._state_scales_for_dataset(mismatched_dataset)


def test_legacy_residual_checkpoint_rejects_tle_only_zero_history() -> None:
    checkpoint = Path(__file__).with_name("models") / "best_model_residual.pth"
    if not checkpoint.is_file():
        pytest.skip("optional teacher checkpoint is not included in the source repository")

    steps = 12
    theta = np.linspace(0, 1, steps, dtype=np.float32)
    positions = np.stack([7000 + theta, theta, theta], axis=1)
    velocities = np.stack([theta, theta, theta], axis=1)
    satellites = pd.DataFrame(
        {
            "positions": [positions],
            "velocities": [velocities],
            "sgp4_positions": [positions.copy()],
            "sgp4_velocities": [velocities.copy()],
            "timestamps": [list(range(steps))],
        },
        index=["CONTRACT-SAT"],
    )
    service = SatellitePredictionService(
        [str(checkpoint)],
        SatelliteGraphBuilder(strategy="distance_based", max_distance=10_000),
        device="cpu",
    )

    with pytest.raises(RuntimeError, match="all-zero residual input"):
        service.satellite_db = satellites


def test_causal_residual_checkpoint_accepts_sgp4_absolute_history() -> None:
    positions = np.tile(np.array([[7000.0, 0.0, 0.0]]), (4, 1))
    velocities = np.tile(np.array([[0.0, 7.5, 0.0]]), (4, 1))
    satellites = pd.DataFrame(
        {
            "positions": [positions],
            "velocities": [velocities],
            "sgp4_positions": [positions.copy()],
            "sgp4_velocities": [velocities.copy()],
        }
    )
    contract = {
        "task_mode": "tle_only",
        "input_mode": "sgp4_absolute",
        "graph_state_source": "sgp4_absolute",
    }

    mode = SatellitePredictionService._validate_input_source_contract(
        satellites, contract, "residual"
    )

    assert mode == "sgp4_absolute"


def test_input_normalization_contract_rejects_nonpositive_scales() -> None:
    positions = np.tile(np.array([[7000.0, 0.0, 0.0]]), (2, 1))
    velocities = np.tile(np.array([[0.0, 7.5, 0.0]]), (2, 1))
    satellites = pd.DataFrame(
        {
            "positions": [positions],
            "velocities": [velocities],
            "sgp4_positions": [positions],
            "sgp4_velocities": [velocities],
        }
    )
    contract = {
        "task_mode": "tle_only",
        "input_mode": "sgp4_absolute",
        "input_normalization": {
            "enabled": True,
            "representation": "sgp4_absolute",
            "position_scale_km": 0.0,
            "velocity_scale_km_s": 7.5,
        },
    }

    with pytest.raises(RuntimeError, match="invalid position_scale_km"):
        SatellitePredictionService._validate_input_source_contract(
            satellites, contract, "residual"
        )


def test_checkpoint_time_step_rejects_misaligned_satellite_data() -> None:
    satellites = pd.DataFrame(
        {
            "timestamps": [[
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:12:00Z",
            ]]
        }
    )

    with pytest.raises(RuntimeError, match="sampling interval"):
        SatellitePredictionService._validate_satellite_time_contract(
            satellites, {"time_step_hours": 0.1}
        )


def test_checkpoint_time_contract_rejects_cross_satellite_misalignment() -> None:
    satellites = pd.DataFrame(
        {
            "timestamps": [
                ["2026-01-01T00:00:00Z", "2026-01-01T00:06:00Z"],
                ["2026-01-01T00:01:00Z", "2026-01-01T00:07:00Z"],
            ],
            "positions": [np.zeros((2, 3)), np.zeros((2, 3))],
        },
        index=["SAT-A", "SAT-B"],
    )

    with pytest.raises(RuntimeError, match="shared time grid"):
        SatellitePredictionService._validate_satellite_time_contract(
            satellites, {"time_step_hours": 0.1}
        )


def test_checkpoint_reference_frame_and_time_scale_are_explicitly_validated() -> None:
    SatellitePredictionService._validate_state_reference_contract(
        {"coordinate_frame": "GCRS", "time_scale": "UTC"}
    )
    with pytest.raises(RuntimeError, match="coordinate frame"):
        SatellitePredictionService._validate_state_reference_contract(
            {"coordinate_frame": "TEME", "time_scale": "UTC"}
        )
    with pytest.raises(RuntimeError, match="coordinate frame"):
        SatellitePredictionService._validate_state_reference_contract(
            {"coordinate_frame": "EarthICRF", "time_scale": "UTC"}
        )
    with pytest.raises(RuntimeError, match="time scale"):
        SatellitePredictionService._validate_state_reference_contract(
            {"coordinate_frame": "GCRS", "time_scale": "TT"}
        )
    with pytest.raises(RuntimeError, match="state units"):
        SatellitePredictionService._validate_state_reference_contract(
            {
                "coordinate_frame": "GCRS",
                "time_scale": "UTC",
                "state_units": "m,m/s",
            }
        )


def test_rolling_residual_prediction_preserves_graph_and_time_contract(monkeypatch) -> None:
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", False)
    monkeypatch.setattr(config, "INCREMENTAL_GRAPH_UPDATE", False)
    service = SatellitePredictionService(
        [],
        SatelliteGraphBuilder(strategy="hybrid", max_distance=10_000),
        device="cpu",
    )
    model = _FixedHorizonModel()
    service._model = model
    service._model_seq_len = model.seq_len
    service._model_pred_len = model.pred_len
    service._expected_input_dim = 6
    service._expected_edge_attr_dim = 7
    service._normalization_contract = {
        "enabled": False,
        "representation": "residual",
        "position_scale_km": 1.0,
        "velocity_scale_km_s": 1.0,
    }
    service._data_contract = {"time_step_hours": 0.1}
    service._inference_config = {
        "EDGE_FEATURE_SET": "r",
        "INCLUDE_RANGE_RATE": False,
        "SEQ_LEN": model.seq_len,
        "PRED_LEN": model.pred_len,
        "RESIDUAL_LEARNING": True,
        "TIME_STEP_HOURS": 0.1,
    }

    steps = 7
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=steps, freq="6min")
    positions_a = np.tile(np.array([[7000.0, 0.0, 0.0]], dtype=np.float32), (steps, 1))
    positions_b = np.tile(np.array([[7001.0, 0.0, 0.0]], dtype=np.float32), (steps, 1))
    velocities = np.tile(np.array([[0.0, 7.5, 0.0]], dtype=np.float32), (steps, 1))
    satellites = pd.DataFrame(
        {
            "positions": [positions_a, positions_b],
            "velocities": [velocities.copy(), velocities.copy()],
            "sgp4_positions": [positions_a.copy(), positions_b.copy()],
            "sgp4_velocities": [velocities.copy(), velocities.copy()],
            "timestamps": [timestamps.tolist(), timestamps.tolist()],
            "plane_id": [0, 0],
        },
        index=["SAT-A", "SAT-B"],
    )
    service._satellite_df = satellites
    service._node_ids = list(satellites.index)

    service.initialize_state(["SAT-A", "SAT-B"])
    result = service.predict_step()

    assert set(result) == {"SAT-A", "SAT-B"}
    assert all(len(value["mean_trajectory"]) == 1 for value in result.values())
    assert service._current_time_idx == 1
