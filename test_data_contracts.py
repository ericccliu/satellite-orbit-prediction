"""Focused regression tests for preprocessing, masking, and split contracts."""

import random
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import torch

import data_preprocessing
from config import config
from data_preprocessing import DataPreprocessor, _resolve_hpop_worker_count
from dataset import SatelliteDataset, collate_fn
from train_model import _split_satellites_by_strata, setup_training_environment


class _TwoNodeGraphBuilder:
    """Small graph fixture that exposes edges touching an invalid node."""

    def build_graph_edges(self, satellites_df, time_index, position_key):
        del satellites_df, time_index, position_key
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.ones((2, config.EDGE_ATTR_DIM), dtype=torch.float)
        return edge_index, edge_attr


class _FailingGraphBuilder:
    def build_graph_edges(self, satellites_df, time_index, position_key):
        del satellites_df, time_index, position_key
        raise RuntimeError("invalid graph fixture")


class _StrictFiniteGraphBuilder:
    """Mimic the production graph builder's strict current-state contract."""

    def build_graph_edges(self, satellites_df, time_index, position_key):
        states = np.stack(
            [np.asarray(values)[time_index] for values in satellites_df[position_key]],
            axis=0,
        )
        if not np.isfinite(states).all():
            raise RuntimeError("non-finite graph state")
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.ones((2, config.EDGE_ATTR_DIM), dtype=torch.float)
        return edge_index, edge_attr


def _state_series(steps: int, invalid: bool = False):
    if invalid:
        return np.zeros((steps, 3), dtype=np.float32), np.zeros((steps, 3), dtype=np.float32)
    positions = np.tile(np.array([[7000.0, 0.0, 0.0]], dtype=np.float32), (steps, 1))
    velocities = np.tile(np.array([[0.0, 7.5, 0.0]], dtype=np.float32), (steps, 1))
    return positions, velocities


def test_orbit_plane_clustering_handles_raan_wrap_without_singletons():
    satellites = pd.DataFrame(
        {
            'raan': [359.0, 1.0, 179.0, 181.0],
            'inclination': [53.0, 53.0, 53.0, 53.0],
        },
        index=['near_zero_a', 'near_zero_b', 'opposite_a', 'opposite_b'],
    )

    labels = DataPreprocessor.assign_orbit_plane_ids(satellites)
    repeated = DataPreprocessor.assign_orbit_plane_ids(satellites)

    assert labels.equals(repeated)
    assert labels['near_zero_a'] == labels['near_zero_b']
    assert labels['opposite_a'] == labels['opposite_b']
    assert labels['near_zero_a'] != labels['opposite_a']
    assert labels.value_counts().min() >= 2

    small_constellation = pd.DataFrame(
        {
            'raan': np.linspace(0.0, 355.0, 72),
            'inclination': np.full(72, 53.0),
        }
    )
    small_labels = DataPreprocessor.assign_orbit_plane_ids(small_constellation)
    assert small_labels.nunique() < len(small_constellation)
    assert small_labels.value_counts().min() >= 2


def test_zero_nodes_stay_zero_and_are_excluded_by_masks():
    steps = 6
    valid_pos, valid_vel = _state_series(steps)
    zero_pos, zero_vel = _state_series(steps, invalid=True)
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(steps)), list(range(steps))],
            'positions': [valid_pos, zero_pos],
            'velocities': [valid_vel, zero_vel],
        },
        index=['valid', 'missing'],
    )
    dataset = SatelliteDataset(
        satellites,
        _TwoNodeGraphBuilder(),
        seq_len=2,
        pred_len=2,
        force_absolute=True,
    )

    sample = dataset[0]
    batch = collate_fn([sample])

    assert torch.all(sample['input_features'][:, 1] == 0)
    assert torch.all(sample['target_features'][:, 1] == 0)
    assert sample['node_mask'].tolist() == [True, False]
    assert not sample['input_node_mask'][:, 1].any()
    assert not sample['target_node_mask'][:, 1].any()
    assert all(edge_index.numel() == 0 for edge_index in sample['edge_index_seq'])
    assert batch['node_mask'].tolist() == [[True, False]]
    assert not batch['input_node_mask'][0, :, 1].any()
    assert not batch['target_node_mask'][0, :, 1].any()


def test_explicit_zero_end_step_is_not_treated_as_missing():
    positions, velocities = _state_series(6)
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(6))],
            'positions': [positions],
            'velocities': [velocities],
        },
        index=['satellite'],
    )
    with pytest.raises(ValueError, match=r"实际0$"):
        SatelliteDataset(
            satellites,
            _TwoNodeGraphBuilder(),
            seq_len=2,
            pred_len=2,
            end_step=0,
            force_absolute=True,
        )


def test_dataset_does_not_silently_replace_graph_errors(monkeypatch):
    monkeypatch.setattr(config, 'GRAPH_FAIL_FAST', True)
    positions, velocities = _state_series(6)
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(6)), list(range(6))],
            'positions': [positions, positions.copy()],
            'velocities': [velocities, velocities.copy()],
        },
        index=['satellite_a', 'satellite_b'],
    )

    with pytest.raises(RuntimeError, match="invalid graph fixture"):
        SatelliteDataset(
            satellites,
            _FailingGraphBuilder(),
            seq_len=2,
            pred_len=2,
            force_absolute=True,
        )


def test_graphs_are_built_from_valid_nodes_and_remapped_to_global_indices():
    steps = 6
    positions = []
    velocities = []
    for offset in (0.0, 10.0, 20.0):
        pos, vel = _state_series(steps)
        pos[:, 0] += offset
        positions.append(pos)
        velocities.append(vel)
    positions[1][1, 0] = np.nan
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(steps)) for _ in range(3)],
            'positions': positions,
            'velocities': velocities,
        },
        index=['node_0', 'invalid_at_t1', 'node_2'],
    )

    dataset = SatelliteDataset(
        satellites,
        _StrictFiniteGraphBuilder(),
        seq_len=2,
        pred_len=2,
        force_absolute=True,
    )

    edge_index, _ = dataset.graph_cache[1]
    assert set(edge_index.flatten().tolist()) == {0, 2}


def test_explicit_residual_inference_does_not_require_fake_hpop_labels(monkeypatch):
    monkeypatch.setattr(config.SCALE, 'NORMALIZE_STATE', False)
    positions, velocities = _state_series(6)
    baseline_positions = positions.copy()
    baseline_positions[:, 0] -= 1.0
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(6))],
            'positions': [positions],
            'velocities': [velocities],
            'sgp4_positions': [baseline_positions],
            'sgp4_velocities': [velocities.copy()],
        },
        index=['satellite'],
    )

    dataset = SatelliteDataset(
        satellites,
        _TwoNodeGraphBuilder(),
        seq_len=2,
        pred_len=2,
        inference_representation='residual',
    )

    assert dataset.data_representation == 'residual'
    assert not dataset.has_hpop_labels
    assert torch.allclose(dataset[0]['input_features'][..., 0], torch.ones(2, 1))


def test_sgp4_cache_uses_tle_and_time_grid_and_remains_metadata_safe(monkeypatch):
    calls = {'at': 0}

    class _Instant:
        def __init__(self, value):
            self.value = value

        def utc_iso(self, places=None):
            del places
            return f"2026-01-01T00:{int(self.value):02d}:00Z"

    class _Times(list):
        def __init__(self, values):
            super().__init__(_Instant(value) for value in values)
            self.tt = np.asarray(values, dtype=np.float64)

    class _Geocentric:
        def __init__(self, value):
            self.position = type('Position', (), {'km': np.array([7000.0 + value, 0.0, 0.0])})()
            self.velocity = type('Velocity', (), {'km_per_s': np.array([0.0, 7.5, 0.0])})()

    class _Satellite:
        def __init__(self, line1, line2, sat_id, ts):
            del line1, line2, sat_id, ts
            self.model = type(
                'Model',
                (),
                {'inclo': 0.5, 'nodeo': 1.0, 'ecco': 0.001, 'a': 1.1},
            )()

        def at(self, instant):
            calls['at'] += 1
            return _Geocentric(instant.value)

    monkeypatch.setattr(data_preprocessing, 'EarthSatellite', _Satellite)
    DataPreprocessor._sgp4_cache.clear()
    lines = ['line-1', 'line-2']

    first = DataPreprocessor._process_single_satellite('SAT', lines, _Times([1.0, 2.0]), object())
    cached = DataPreprocessor._process_single_satellite('SAT', lines, _Times([1.0, 2.0]), object())
    changed_time = DataPreprocessor._process_single_satellite(
        'SAT', lines, _Times([3.0, 4.0]), object()
    )

    assert first is not None and cached is not None and changed_time is not None
    assert calls['at'] == 4
    assert cached['inclination'] == pytest.approx(first['inclination'])
    assert np.array_equal(first['positions'], first['sgp4_positions'])
    assert np.array_equal(first['velocities'], first['sgp4_velocities'])
    assert not np.array_equal(first['positions'], changed_time['positions'])


def test_preprocessing_never_substitutes_wall_time_for_invalid_timestamps(monkeypatch):
    monkeypatch.setattr(config, 'USE_HPOP_LABELS', False)

    with pytest.raises(TypeError, match='Propagation timestamps'):
        DataPreprocessor.tle_to_eci_sequence(
            {'SAT': ['line-1', 'line-2']},
            time_steps=[object()],
        )


def test_singleton_strata_use_reproducible_satellite_disjoint_validation():
    satellites = pd.DataFrame(
        {
            'sat_id': ['A', 'A', 'B', 'C', 'D'],
            'plane_id': [0, 0, 1, 2, 3],
            'alt_bin': [0, 0, 0, 0, 0],
            'inc_bin': [0, 0, 0, 0, 0],
        }
    )

    train_a, val_a = _split_satellites_by_strata(
        satellites,
        stratum_columns=('plane_id', 'alt_bin', 'inc_bin'),
        val_ratio=0.2,
        seed=17,
    )
    train_b, val_b = _split_satellites_by_strata(
        satellites,
        stratum_columns=('plane_id', 'alt_bin', 'inc_bin'),
        val_ratio=0.2,
        seed=17,
    )

    train_ids = set(train_a['sat_id'])
    val_ids = set(val_a['sat_id'])
    assert val_ids
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(satellites['sat_id'])
    assert set(train_a['sat_id']) == set(train_b['sat_id'])
    assert set(val_a['sat_id']) == set(val_b['sat_id'])


def test_hpop_requested_without_backend_fails_explicitly(monkeypatch):
    monkeypatch.setattr(config, 'USE_HPOP_LABELS', True)
    monkeypatch.setattr(data_preprocessing, '_HPOP_AVAILABLE', False)

    with pytest.raises(RuntimeError, match='HPOP labels were requested'):
        DataPreprocessor.tle_to_eci_sequence({'SAT-1': ['line1', 'line2']}, time_steps=[])


def test_preprocessing_timestamps_preserve_fractional_utc_seconds():
    from skyfield.api import load

    timescale = load.timescale()
    requested = datetime(
        2002, 5, 4, 11, 45, 15, 123456, tzinfo=timezone.utc
    )
    time_steps = [timescale.from_datetime(requested)]
    result = DataPreprocessor._process_single_satellite(
        "AQUA",
        [
            "1 27421U 02021A   02124.48976499 -.00021470  00000-0 -89879-2 0    20",
            "2 27421  98.7490 199.5121 0001333 133.9522 226.1918 14.26113993    62",
        ],
        time_steps,
        timescale,
    )

    assert result is not None
    assert result["timestamps"] == ["2002-05-04T11:45:15.123456Z"]


def test_gmat_label_generation_is_forced_to_parent_process(monkeypatch):
    monkeypatch.setattr(config, "HPOP_PARALLEL_WORKERS", 8)
    monkeypatch.setattr(config, "GMAT_MAX_WORKERS", 4)

    assert _resolve_hpop_worker_count("gmat_r2022a_cli") == 1
    assert _resolve_hpop_worker_count("gmat_cli") == 1
    expected_simplified = 1 if data_preprocessing.os.name == "nt" else 8
    assert _resolve_hpop_worker_count("simplified") == expected_simplified


def test_baseline_only_data_cannot_enter_residual_mode(monkeypatch):
    monkeypatch.setattr(config, 'RESIDUAL_LEARNING', True)
    steps = 6
    positions, velocities = _state_series(steps)
    satellites = pd.DataFrame(
        {
            'timestamps': [list(range(steps))],
            'positions': [positions],
            'velocities': [velocities],
            'sgp4_positions': [positions.copy()],
            'sgp4_velocities': [velocities.copy()],
            'label_source': ['sgp4_absolute'],
        },
        index=['sgp4-only'],
    )

    dataset = SatelliteDataset(
        satellites,
        _TwoNodeGraphBuilder(),
        seq_len=2,
        pred_len=2,
    )

    assert dataset.data_representation == 'absolute'
    assert 'baseline_input_features' not in dataset[0]


def test_training_environment_reseeds_python_numpy_and_torch(monkeypatch):
    monkeypatch.setattr(config, 'RANDOM_SEED', 12345)
    monkeypatch.setattr(config, 'DETERMINISTIC_TRAINING', True)
    monkeypatch.setattr(config, 'CUDNN_BENCHMARK', False)

    setup_training_environment()
    first = (random.random(), float(np.random.random()), torch.rand(3))
    setup_training_environment()
    second = (random.random(), float(np.random.random()), torch.rand(3))

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
