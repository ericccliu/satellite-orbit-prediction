import copy
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from config import config
from model_architecture import OrbitalTransformer
from physics_constraints import physics_loss
from training import CHECKPOINT_VERSION, POSITION_METRIC_NAME, SatelliteTrainer


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.input_dim = 6
        self.edge_attr_dim = 7
        self.seq_len = 2
        self.pred_len = 2
        self.last_hidden_state = None

    def forward(self, *args, **kwargs):  # pragma: no cover - helper only
        raise NotImplementedError

    def get_architecture(self):
        return {
            "model_type": "TinyModel",
            "input_dim": self.input_dim,
            "edge_attr_dim": self.edge_attr_dim,
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
        }


class _ZeroForecastModel(_TinyModel):
    def forward(self, x, edge_index_seq, edge_attr_seq, node_mask=None):
        del edge_index_seq, edge_attr_seq, node_mask
        shape = (x.shape[0], self.pred_len, x.shape[2], 6)
        return torch.zeros(shape, device=x.device, dtype=x.dtype) * self.weight


class _ScalarForecastModel(_TinyModel):
    def forward(self, x, edge_index_seq, edge_attr_seq, node_mask=None):
        del edge_index_seq, edge_attr_seq, node_mask
        marker = x.mean() * 0.0
        return (self.weight + marker).expand(x.shape[0], self.pred_len, x.shape[2], 6)


def _trainer():
    return SatelliteTrainer(
        model=_TinyModel(),
        train_loader=[],
        val_loader=[],
        device=torch.device("cpu"),
        max_epochs=1,
    )


def test_position_metric_is_global_rms_3d():
    trainer = _trainer()
    pred = torch.zeros(1, 2, 1, 3)
    target = torch.tensor([[[[1.0, 0.0, 0.0]], [[3.0, 4.0, 0.0]]]])
    sse, count = trainer._masked_sse_and_count(
        pred,
        target,
        node_mask=torch.ones(1, 1),
        horizon_mask=torch.ones(1, 2),
        vector_norm=True,
    )

    assert count.item() == 2
    assert math.sqrt((sse / count).item()) == pytest.approx(math.sqrt(13.0))


def test_validation_aggregates_sse_across_unequal_valid_counts(monkeypatch):
    monkeypatch.setattr(config.SCALE, "NORMALIZE_STATE", False)
    monkeypatch.setattr(config, "RESIDUAL_LEARNING", False)

    def batch(target, horizon_mask):
        return {
            "input_features": torch.zeros(1, 2, 1, 6),
            "target_features": target,
            "edge_index_seq": [torch.empty(2, 0, dtype=torch.long) for _ in range(2)],
            "edge_attr_seq": [torch.empty(0, 7) for _ in range(2)],
            "node_mask": torch.ones(1, 1, dtype=torch.bool),
            "target_horizon_mask": horizon_mask,
        }

    first_target = torch.zeros(1, 2, 1, 6)
    first_target[0, 0, 0, 0] = 1.0
    second_target = torch.zeros(1, 2, 1, 6)
    second_target[0, 0, 0, :3] = torch.tensor([3.0, 4.0, 0.0])
    second_target[0, 1, 0, :3] = torch.tensor([0.0, 0.0, 12.0])
    val_loader = [
        batch(first_target, torch.tensor([[1.0, 0.0]])),
        batch(second_target, torch.tensor([[1.0, 1.0]])),
    ]
    trainer = SatelliteTrainer(
        model=_ZeroForecastModel(),
        train_loader=[],
        val_loader=val_loader,
        device=torch.device("cpu"),
        max_epochs=1,
    )

    rms_3d, _, _ = trainer.validate()

    assert rms_3d == pytest.approx(math.sqrt((1.0 + 25.0 + 144.0) / 3.0))


def test_validation_reports_global_velocity_rms(monkeypatch):
    monkeypatch.setattr(config.SCALE, "NORMALIZE_STATE", False)
    monkeypatch.setattr(config, "RESIDUAL_LEARNING", False)
    target = torch.zeros(1, 2, 1, 6)
    target[0, 0, 0, 3:6] = torch.tensor([3.0, 4.0, 0.0])
    target[0, 1, 0, 3:6] = torch.tensor([0.0, 0.0, 12.0])
    batch = {
        "input_features": torch.zeros(1, 2, 1, 6),
        "target_features": target,
        "edge_index_seq": [torch.empty(2, 0, dtype=torch.long) for _ in range(2)],
        "edge_attr_seq": [torch.empty(0, 7) for _ in range(2)],
        "node_mask": torch.ones(1, 1, dtype=torch.bool),
        "target_horizon_mask": torch.ones(1, 2),
    }
    trainer = SatelliteTrainer(
        model=_ZeroForecastModel(),
        train_loader=[],
        val_loader=[batch],
        device=torch.device("cpu"),
        max_epochs=1,
    )

    _, _, metrics = trainer.validate()

    assert metrics["velocity_rms_km_s"] == pytest.approx(math.sqrt((25.0 + 144.0) / 2.0))


def test_absolute_restore_cache_does_not_reuse_half_precision_scale():
    trainer = _trainer()
    half = trainer._restore_absolute_state(torch.ones(1, 1, 1, 6, dtype=torch.float16), None)
    full = trainer._restore_absolute_state(torch.ones(1, 1, 1, 6, dtype=torch.float32), None)

    assert half.dtype == torch.float32
    assert full.dtype == torch.float32
    assert trainer._scale_tensor_cache.dtype == torch.float32


def test_physics_loss_ignores_padded_transitions_and_nodes(monkeypatch):
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 0.1)
    states = torch.zeros(1, 3, 2, 6)
    states[0, 0, 0, 0] = 0.0
    states[0, 1, 0, 0] = 360.0
    states[0, :2, 0, 3] = 1.0

    # Invalid horizon and invalid node contain deliberately huge violations.
    states[0, 2, 0, 0] = 1e9
    states[0, :, 1, 0] = torch.tensor([0.0, 1e8, -1e8])

    initial = states[:, 0].clone()
    initial[0, 0, 0] = -360.0
    initial[0, 0, 3] = 1.0
    loss = physics_loss(
        states,
        initial,
        features=None,
        mode="derivative",
        states_are_absolute=True,
        node_mask=torch.tensor([[1.0, 0.0]]),
        horizon_mask=torch.tensor([[1.0, 1.0, 0.0]]),
    )

    assert loss.item() == pytest.approx(0.0, abs=1e-12)


def test_derivative_physics_constrains_last_observation_to_first_prediction(monkeypatch):
    monkeypatch.setattr(config, "TIME_STEP_HOURS", 0.1)
    initial = torch.tensor([[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]])
    predictions = torch.zeros(1, 2, 1, 6)
    predictions[0, 0, 0, 0] = 1000.0
    predictions[0, 1, 0, 0] = 1360.0
    predictions[0, :, 0, 3] = 1.0

    loss = physics_loss(
        predictions,
        initial,
        features=None,
        mode="derivative",
        states_are_absolute=True,
        node_mask=torch.ones(1, 1),
        horizon_mask=torch.ones(1, 2),
    )

    assert loss.item() > 0.0


def test_conservation_physics_is_finite_for_masked_half_precision_zero_nodes():
    initial = torch.tensor(
        [[[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [0.0] * 6]],
        dtype=torch.float16,
    )
    predictions = initial.unsqueeze(1).repeat(1, 2, 1, 1)

    loss = physics_loss(
        predictions,
        initial,
        features=None,
        mode="conservation",
        states_are_absolute=True,
        node_mask=torch.tensor([[1.0, 0.0]]),
        horizon_mask=torch.ones(1, 2),
    )

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def _training_batch(*, nonfinite=False):
    inputs = torch.zeros(1, 2, 1, 6)
    if nonfinite:
        inputs.fill_(float('nan'))
    return {
        "input_features": inputs,
        "target_features": torch.zeros(1, 2, 1, 6),
        "edge_index_seq": [torch.empty(2, 0, dtype=torch.long) for _ in range(2)],
        "edge_attr_seq": [torch.empty(0, 7) for _ in range(2)],
        "node_mask": torch.ones(1, 1, dtype=torch.bool),
        "target_horizon_mask": torch.ones(1, 2),
    }


@pytest.mark.parametrize("skip_middle", [False, True])
def test_gradient_accumulation_normalizes_actual_tail_window(monkeypatch, skip_middle):
    monkeypatch.setattr(config, "GRAD_ACC_STEPS", 2)
    monkeypatch.setattr(config, "POSITION_LOSS_WEIGHT", 1.0)
    monkeypatch.setattr(config, "VELOCITY_LOSS_WEIGHT", 1.0)
    monkeypatch.setattr(config, "REAL_POS_LOSS_WEIGHT", 0.0)
    monkeypatch.setattr(config, "PHYSICS_LOSS_WEIGHT", 0.0)
    monkeypatch.setattr(config, "MANEUVER_LOSS_WEIGHT", 0.0)
    monkeypatch.setattr(config, "USE_HUBER_LOSS", False)
    monkeypatch.setattr(config, "TEMPORAL_WEIGHT_MODE", "none")
    monkeypatch.setattr(config, "GRADIENT_CLIP", 0.0)
    monkeypatch.setattr(config, "USE_MIXED_PRECISION", False)
    model = _ScalarForecastModel()
    loader = [
        _training_batch(),
        _training_batch(nonfinite=skip_middle),
        _training_batch(),
    ]
    trainer = SatelliteTrainer(
        model=model,
        train_loader=loader,
        val_loader=[],
        device=torch.device("cpu"),
        max_epochs=1,
    )
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    trainer.train_epoch(0)

    assert model.weight.item() == pytest.approx(0.64, abs=1e-6)


def test_checkpoint_preserves_interpretation_contract(tmp_path):
    trainer = _trainer()
    checkpoint_path = tmp_path / "model.pth"
    trainer._save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["checkpoint_version"] == CHECKPOINT_VERSION
    assert checkpoint["metric_name"] == POSITION_METRIC_NAME
    assert checkpoint["normalization"]["position_scale_km"] == trainer.pos_scale
    assert checkpoint["data_contract"]["pred_len"] == trainer.full_pred_len
    assert checkpoint["data_contract"]["graph_strategy"] == config.GRAPH_STRATEGY
    assert checkpoint["data_contract"]["allow_partial_horizon"] == bool(
        config.ALLOW_PARTIAL_HORIZON
    )
    assert checkpoint["data_contract"]["min_effective_pred_ratio"] == pytest.approx(
        config.MIN_EFFECTIVE_PRED_RATIO
    )
    assert checkpoint["manifest"]["label_provenance"]["source"] == "unknown"
    assert checkpoint["manifest"]["runtime"]["torch"] == str(torch.__version__)
    reproducibility = checkpoint["manifest"]["runtime"]["reproducibility"]
    assert reproducibility["seed"] == config.RANDOM_SEED
    assert reproducibility["deterministic_algorithms_enabled"] == bool(
        torch.are_deterministic_algorithms_enabled()
    )

    lightweight = torch.load(
        tmp_path / "model_simplified.pth", map_location="cpu", weights_only=False
    )
    assert "model_state_dict" in lightweight
    assert lightweight["normalization"] == checkpoint["normalization"]


def test_checkpoint_rejects_wrong_normalization_scale():
    trainer = _trainer()
    checkpoint = {
        "residual_learning": config.RESIDUAL_LEARNING,
        "normalization": {
            "enabled": trainer.use_normalization,
            "position_scale_km": trainer.pos_scale * 2.0,
            "velocity_scale_km_s": trainer.vel_scale,
        },
    }

    with pytest.raises(ValueError, match="position_scale_km mismatch"):
        trainer._validate_checkpoint_contract(checkpoint)


def test_checkpoint_rejects_horizon_policy_mismatch(monkeypatch):
    trainer = _trainer()
    manifest = trainer._checkpoint_manifest()
    checkpoint = {
        "residual_learning": config.RESIDUAL_LEARNING,
        "normalization": manifest["normalization"],
        "data_contract": manifest["data_contract"],
        "manifest": manifest,
    }

    monkeypatch.setattr(
        config,
        "ALLOW_PARTIAL_HORIZON",
        not checkpoint["data_contract"]["allow_partial_horizon"],
    )
    with pytest.raises(ValueError, match="allow_partial_horizon mismatch"):
        trainer._validate_checkpoint_contract(checkpoint)


def test_checkpoint_resume_rejects_frame_and_force_model_mismatch():
    import pandas as pd

    trainer = _trainer()
    frame = pd.DataFrame(
        {
            "label_source": ["gmat_tle_experimental"],
            "propagator_backend": ["gmat_r2022a_cli"],
            "propagator_backend_version": ["R2022a"],
            "state_frame": ["GCRS"],
            "native_state_frame": ["EarthICRF"],
            "native_residual_frame": ["EarthICRF"],
            "baseline_frame": ["GCRS"],
            "frame_transform": ["differential_coregistration:test"],
            "time_scale": ["UTC"],
            "state_units": ["km,km/s"],
            "force_model_fingerprint": ["a" * 64],
        }
    )
    trainer.train_loader = SimpleNamespace(
        dataset=SimpleNamespace(satellites_df=frame)
    )
    manifest = trainer._checkpoint_manifest()
    checkpoint = {
        "residual_learning": config.RESIDUAL_LEARNING,
        "normalization": manifest["normalization"],
        "data_contract": manifest["data_contract"],
        "manifest": manifest,
    }
    trainer._validate_checkpoint_contract(checkpoint)

    wrong_frame = copy.deepcopy(checkpoint)
    wrong_frame["data_contract"]["coordinate_frame"] = "EarthICRF"
    with pytest.raises(ValueError, match="coordinate_frame mismatch"):
        trainer._validate_checkpoint_contract(wrong_frame)

    wrong_force_model = copy.deepcopy(checkpoint)
    wrong_force_model["manifest"]["label_provenance"][
        "force_model_fingerprint_set_hash"
    ] = "f" * 64
    with pytest.raises(ValueError, match="force_model_fingerprint_set_hash mismatch"):
        trainer._validate_checkpoint_contract(wrong_force_model)


def test_orbital_transformer_is_node_permutation_equivariant_by_default():
    torch.manual_seed(7)
    model = OrbitalTransformer(
        input_dim=6,
        hidden_dim=16,
        output_dim=6,
        num_nodes=3,
        seq_len=2,
        pred_len=2,
        num_layers=1,
        heads=2,
        attn_heads=2,
        edge_attr_dim=7,
        dropout=0.0,
        decoder_layers=1,
    ).eval()
    assert model.use_node_embed is False

    x = torch.randn(1, 2, 3, 6)
    empty_edges = [torch.empty(2, 0, dtype=torch.long) for _ in range(2)]
    empty_attrs = [torch.empty(0, 7) for _ in range(2)]
    permutation = torch.tensor([2, 0, 1])

    with torch.no_grad():
        expected = model(x, empty_edges, empty_attrs)[:, :, permutation]
        actual = model(x[:, :, permutation], empty_edges, empty_attrs)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
