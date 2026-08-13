"""Focused tests for causal baseline comparison utilities."""

import numpy as np
import pytest

from compare_baselines import (
    _checkpoint_spec,
    _constellation_conditioned_predictions,
    _configure_data_contract,
    _per_constellation_metrics,
    _per_satellite_metrics,
    trajectory_metrics,
)


def test_checkpoint_spec_accepts_named_and_path_only_values():
    assert _checkpoint_spec('teacher=results/model.pth')[0] == 'teacher'
    assert _checkpoint_spec('results/model.pth')[0] == 'model'


def test_trajectory_metrics_uses_vector_rms_and_physical_scales():
    target = np.zeros((1, 2, 6), dtype=np.float64)
    prediction = np.zeros_like(target)
    prediction[0, 0, :3] = [3.0, 4.0, 0.0]
    prediction[0, 0, 3:6] = [0.0, 3.0, 4.0]

    metrics = trajectory_metrics(
        prediction,
        target,
        position_scale_km=2.0,
        velocity_scale_km_s=0.5,
    )

    assert metrics['position_rms_3d_km'] == pytest.approx(10.0 / np.sqrt(2.0))
    assert metrics['velocity_rms_3d_km_s'] == pytest.approx(2.5 / np.sqrt(2.0))
    assert metrics['position_rms_by_lead_km'] == pytest.approx([10.0, 0.0])
    assert metrics['position_rms_by_prefix_steps_km'] == pytest.approx(
        {'1': 10.0, '2': 10.0 / np.sqrt(2.0)}
    )


def test_trajectory_metrics_rejects_shape_and_nonfinite_contract_violations():
    with pytest.raises(ValueError, match='share'):
        trajectory_metrics(
            np.zeros((1, 2, 6)),
            np.zeros((1, 3, 6)),
            position_scale_km=1.0,
            velocity_scale_km_s=1.0,
        )

    values = np.zeros((1, 2, 6))
    values[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        trajectory_metrics(
            values,
            np.zeros_like(values),
            position_scale_km=1.0,
            velocity_scale_km_s=1.0,
        )


def test_comparison_rejects_partial_horizon_training_contract():
    with pytest.raises(ValueError, match="full horizons only"):
        _configure_data_contract(
            {
                'task_mode': 'tle_only',
                'input_mode': 'sgp4_absolute',
                'target_representation': 'residual',
                'allow_partial_horizon': True,
            },
            {},
        )


def test_per_satellite_metrics_preserve_node_identity():
    target = np.zeros((3, 2, 6), dtype=np.float64)
    prediction = np.zeros_like(target)
    prediction[0, :, 0] = 1.0
    prediction[1, :, 0] = 3.0
    prediction[2, :, 0] = 4.0

    metrics = _per_satellite_metrics(
        prediction,
        target,
        np.asarray(['SAT-A', 'SAT-B', 'SAT-A']),
        position_scale_km=1.0,
        velocity_scale_km_s=1.0,
    )

    assert metrics['SAT-A']['valid_node_windows'] == 2
    assert metrics['SAT-A']['position_rms_3d_km'] == pytest.approx(
        np.sqrt((1.0 + 16.0) / 2.0)
    )
    assert metrics['SAT-B']['position_rms_3d_km'] == pytest.approx(3.0)


def test_per_constellation_metrics_group_prefixed_satellite_ids():
    target = np.zeros((3, 2, 6), dtype=np.float64)
    prediction = np.zeros_like(target)
    prediction[0, :, 0] = 1.0
    prediction[1, :, 0] = 3.0
    prediction[2, :, 0] = 4.0

    metrics = _per_constellation_metrics(
        prediction,
        target,
        np.asarray(['oneweb::A', 'kuiper::B', 'oneweb::C']),
        position_scale_km=1.0,
        velocity_scale_km_s=1.0,
    )

    assert metrics['oneweb']['valid_node_windows'] == 2
    assert metrics['oneweb']['position_rms_3d_km'] == pytest.approx(
        np.sqrt((1.0 + 16.0) / 2.0)
    )
    assert metrics['kuiper']['position_rms_3d_km'] == pytest.approx(3.0)


def test_constellation_conditioned_baselines_use_only_matching_training_group():
    x_train = np.asarray([[0.0], [1.0], [0.0], [1.0]])
    y_train = np.zeros((4, 1, 6), dtype=np.float64)
    y_train[:2, :, 0] = 1.0
    y_train[2:, :, 0] = 10.0
    train_ids = np.asarray(['oneweb::A', 'oneweb::B', 'kuiper::C', 'kuiper::D'])
    x_val = np.asarray([[0.5], [0.5]])
    val_ids = np.asarray(['oneweb::V', 'kuiper::V'])

    mean_prediction, ridge_prediction, counts = _constellation_conditioned_predictions(
        x_train,
        y_train,
        train_ids,
        x_val,
        val_ids,
        ridge_alpha=1.0,
    )

    assert mean_prediction[:, 0, 0] == pytest.approx([1.0, 10.0])
    assert ridge_prediction[:, 0, 0] == pytest.approx([1.0, 10.0])
    assert counts == {'kuiper': 2, 'oneweb': 2}
