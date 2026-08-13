"""Focused contract tests for teacher distillation and student training."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from config import config
from distill_generate import (
    _sgp4_state_arrays,
    build_distillation_contract,
    write_distillation_artifact,
)
from distilled_dataset import DistilledSotaDataset
from train_student import _split_graph_data, build_student_checkpoint, evaluate


class _GraphBuilder:
    def build_graph_edges(self, dataframe, timestep, positions_key):
        node_count = len(dataframe)
        if node_count < 2:
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1))
        edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        return edges, torch.ones((2, 1), dtype=torch.float32)


class _ZeroModel(nn.Module):
    def forward(self, data):
        return torch.zeros_like(data.y_teacher_labels)


def test_distillation_history_uses_explicit_sgp4_baseline():
    numerical = np.full((3, 3), 9.0, dtype=np.float32)
    baseline = np.full((3, 3), 2.0, dtype=np.float32)
    row = pd.Series(
        {
            "positions": numerical,
            "velocities": numerical,
            "sgp4_positions": baseline,
            "sgp4_velocities": baseline,
            "label_source": "hpop",
        }
    )

    position, velocity = _sgp4_state_arrays(row, "sat")

    np.testing.assert_array_equal(position, baseline)
    np.testing.assert_array_equal(velocity, baseline)


class _CheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.input_dim = 6
        self.seq_len = 2
        self.pred_len = 2
        self.hidden_dim = 8


def _trajectory_frame(*, normalized: bool = False) -> pd.DataFrame:
    rows = []
    for satellite_id, position_offset in (("sat-a", 1.0), ("sat-b", 2.0)):
        for timestamp in range(4):
            # Values are deliberately small enough that old magnitude heuristics
            # would have mistaken absolute values for normalized values.
            position = position_offset + timestamp
            velocity = 0.5 + timestamp * 0.1
            if normalized:
                position /= config.SCALE.POS_LEO_MEAN
                velocity /= config.SCALE.VEL_LEO_MEAN
            rows.append(
                {
                    "satellite_id": satellite_id,
                    "timestamp": timestamp,
                    "x": position,
                    "y": 0.0,
                    "z": 0.0,
                    "vx": velocity,
                    "vy": 0.0,
                    "vz": 0.0,
                    "is_prediction": timestamp >= 2,
                }
            )
    return pd.DataFrame(rows)


def test_modern_artifact_persists_teacher_provenance_and_never_guesses_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQ_LEN", 2)
    contract = build_distillation_contract(
        teacher_mode="model",
        label_source="teacher_model_absolute",
        horizon=2,
        teacher_checkpoints=["models/teacher.pth"],
    )
    output = tmp_path / "distilled.csv"
    sidecar = write_distillation_artifact(_trajectory_frame(), output, "csv", contract)

    written = pd.read_csv(output)
    assert written["teacher_mode"].unique().tolist() == ["model"]
    assert written["label_source"].unique().tolist() == ["teacher_model_absolute"]
    assert written["teacher_checkpoint_representation"].unique().tolist() == ["absolute"]
    assert written["state_representation"].unique().tolist() == ["absolute"]
    assert sidecar.exists()

    dataset = DistilledSotaDataset(
        str(output), graph_builder=_GraphBuilder(), seq_len=2, pred_len=2
    )
    # The first absolute x=1 km becomes 1/7000 for student normalization; it
    # must not be multiplied by a guessed scale before that normalization.
    assert dataset.get_full_graph_data().x_history[0, 0, 0].item() == pytest.approx(
        1.0 / config.SCALE.POS_LEO_MEAN
    )

    assert dataset.data_contract["teacher_checkpoints"] == ["models/teacher.pth"]


def test_legacy_data_requires_explicit_representation_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQ_LEN", 2)
    monkeypatch.setattr(config, "PRED_LEN", 2)
    output = tmp_path / "legacy.csv"
    _trajectory_frame(normalized=True).to_csv(output, index=False)

    with pytest.raises(ValueError, match="no explicit data contract"):
        DistilledSotaDataset(str(output), graph_builder=_GraphBuilder())
    with pytest.raises(ValueError, match="cannot be restored safely"):
        DistilledSotaDataset(
            str(output), graph_builder=_GraphBuilder(), legacy_contract="residual"
        )

    with pytest.warns(RuntimeWarning, match="caller-selected"):
        dataset = DistilledSotaDataset(
            str(output), graph_builder=_GraphBuilder(), legacy_contract="normalized"
        )
    # Explicit normalized legacy data is restored and re-normalized exactly once.
    assert dataset.get_full_graph_data().x_history[0, 0, 0].item() == pytest.approx(
        1.0 / config.SCALE.POS_LEO_MEAN
    )

    # Old files also lack shape metadata, so an explicit caller override must
    # remain usable instead of being compared against today's config defaults.
    monkeypatch.setattr(config, "SEQ_LEN", 6)
    monkeypatch.setattr(config, "PRED_LEN", 24)
    with pytest.warns(RuntimeWarning, match="caller-selected"):
        overridden = DistilledSotaDataset(
            str(output),
            graph_builder=_GraphBuilder(),
            legacy_contract="normalized",
            seq_len=2,
            pred_len=2,
        )
    assert overridden.data_contract["sequence"]["seq_len"] == 2
    assert overridden.data_contract["sequence"]["pred_len"] == 2


def test_satellite_split_is_seeded_disjoint_and_keeps_complete_horizons():
    node_count = 6
    graph = Data(
        x_history=torch.randn(node_count, 2, 6),
        y_teacher_labels=torch.randn(node_count, 2, 6),
        edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long),
        edge_attr=torch.ones((5, 1)),
    )
    # Repeated windows for sat-0 emulate a future multi-window artifact.  Both
    # must land in one split, never one in train and one in validation.
    graph.node_ids = ["sat-0", "sat-0", "sat-1", "sat-2", "sat-3", "sat-4"]
    graph.num_nodes = node_count

    train_a, validation_a = _split_graph_data(graph, val_ratio=1 / 3, seed=23)
    train_b, validation_b = _split_graph_data(graph, val_ratio=1 / 3, seed=23)

    assert train_a.node_ids == train_b.node_ids
    assert validation_a.node_ids == validation_b.node_ids
    assert set(train_a.node_ids).isdisjoint(validation_a.node_ids)
    assert set(train_a.node_ids) | set(validation_a.node_ids) == set(graph.node_ids)
    assert train_a.node_ids.count("sat-0") in {0, 2}
    assert validation_a.node_ids.count("sat-0") in {0, 2}
    assert train_a.y_teacher_labels.shape[1:] == graph.y_teacher_labels.shape[1:]
    assert validation_a.y_teacher_labels.shape[1:] == graph.y_teacher_labels.shape[1:]
    assert train_a.edge_index.numel() == 0 or train_a.edge_index.max().item() < train_a.num_nodes


def test_validation_reports_restored_3d_position_and_velocity_rms():
    labels = torch.zeros(2, 2, 6)
    labels[..., 0] = 1.0
    labels[..., 3] = 1.0
    graph = Data(y_teacher_labels=labels)
    graph.x_history = torch.zeros(2, 2, 6)
    graph.student_normalized = True
    graph.state_scales = {"position_scale_km": 10.0, "velocity_scale_km_s": 2.0}

    loss, metrics = evaluate(_ZeroModel(), graph, torch.device("cpu"))

    assert loss == pytest.approx(1.0 / 3.0)
    assert metrics["position_rms_km"] == pytest.approx(10.0)
    assert metrics["velocity_rms_km_s"] == pytest.approx(2.0)


def test_student_checkpoint_contains_scales_and_data_contract(tmp_path):
    dataset = SimpleNamespace(
        student_normalized=True,
        state_scales={"position_scale_km": 7000.0, "velocity_scale_km_s": 7.5},
        data_contract={"contract_version": 1, "teacher_mode": "model"},
    )
    checkpoint = build_student_checkpoint(
        _CheckpointModel(),
        dataset,
        epoch=4,
        metrics={"position_rms_km": 12.0, "velocity_rms_km_s": 0.02},
        split_seed=42,
        val_ratio=0.15,
    )

    assert checkpoint["state_scales"]["position_scale_km"] == 7000.0
    assert checkpoint["data_contract"]["teacher_mode"] == "model"
    assert checkpoint["split"]["strategy"] == "seeded_satellite_disjoint"
    assert checkpoint["metrics"]["velocity_rms_km_s"] == pytest.approx(0.02)

    output = tmp_path / "student.pth"
    torch.save(checkpoint, output)
    loaded = torch.load(output, map_location="cpu", weights_only=False)
    assert loaded["state_scales"] == checkpoint["state_scales"]
    assert loaded["data_contract"] == checkpoint["data_contract"]
