"""Offline compatibility tests for student-model checkpoint loading."""

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch

from deploy_student import build_student_model_from_checkpoint as build_deployment_model
from predict_student import (
    StudentPredictor,
    build_student_model_from_checkpoint,
    load_student_checkpoint,
)
from student_model import LightweightStudentSTGNN


def _model() -> LightweightStudentSTGNN:
    return LightweightStudentSTGNN(input_dim=6, seq_len=2, pred_len=3, hidden_dim=8)


def _metadata_checkpoint(model: LightweightStudentSTGNN) -> dict:
    scales = {'position_scale_km': 10.0, 'velocity_scale_km_s': 0.5}
    return {
        'checkpoint_version': 1,
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_dim': 6,
            'seq_len': 2,
            'pred_len': 3,
            'hidden_dim': 8,
        },
        # Student output is normalized even though the distilled artifact was absolute.
        'training_representation': 'normalized',
        'state_scales': scales,
        'data_contract': {
            'contract_version': 1,
            'state_representation': 'absolute',
            'state_units': {'position': 'km', 'velocity': 'km/s'},
            'normalization': {
                'storage_normalized': False,
                **scales,
            },
            'sequence': {'seq_len': 2, 'pred_len': 3, 'time_step_hours': 1.0},
        },
    }


def _satellites() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'positions': [np.zeros((5, 3), dtype=np.float32)],
            'velocities': [np.zeros((5, 3), dtype=np.float32)],
        },
        index=['SAT-1'],
    )


def test_metadata_checkpoint_loads_for_prediction_and_deployment(tmp_path):
    path = tmp_path / 'metadata.pth'
    torch.save(_metadata_checkpoint(_model()), path)

    checkpoint = load_student_checkpoint(path)
    predictor = StudentPredictor(str(path), device='cpu')
    predictor.load_model(input_dim=6, seq_len=2, pred_len=3, checkpoint=checkpoint)
    deployed_model = build_deployment_model(
        checkpoint,
        input_dim=6,
        seq_len=2,
        pred_len=3,
        default_hidden_dim=99,
        device=torch.device('cpu'),
    )

    assert checkpoint['legacy'] is False
    assert predictor.model.hidden_dim == 8
    assert deployed_model.hidden_dim == 8
    assert predictor._output_representation == 'normalized'
    assert predictor._state_scales == {'position_scale_km': 10.0, 'velocity_scale_km_s': 0.5}


def test_metadata_aliases_scales_and_contract_are_supported(tmp_path):
    payload = _metadata_checkpoint(_model())
    payload['scales'] = payload.pop('state_scales')
    payload['contract'] = payload.pop('data_contract')
    path = tmp_path / 'metadata-aliases.pth'
    torch.save(payload, path)

    checkpoint = load_student_checkpoint(path)

    assert checkpoint['legacy'] is False
    assert checkpoint['state_scales']['position_scale_km'] == 10.0
    assert checkpoint['data_contract']['sequence']['pred_len'] == 3


def test_metadata_scales_are_used_for_output_restoration_not_runtime_config(tmp_path):
    path = tmp_path / 'metadata.pth'
    torch.save(_metadata_checkpoint(_model()), path)
    predictor = StudentPredictor(str(path), device='cpu')
    predictor.load_model(input_dim=6, seq_len=2, pred_len=3)

    results = predictor._build_results_dataframe(
        {'SAT-1': np.ones((3, 6), dtype=np.float32)},
        _satellites(),
        prediction_horizon=3,
    )
    row = results.iloc[0]

    assert row['predicted_positions'][0] == pytest.approx([10.0, 10.0, 10.0])
    assert row['predicted_velocities'][0] == pytest.approx([0.5, 0.5, 0.5])
    assert row['position_rmse_km'] == pytest.approx(math.sqrt(300.0))


def test_metadata_checkpoint_rejects_inconsistent_architecture_and_scales(tmp_path):
    invalid = _metadata_checkpoint(_model())
    invalid['state_scales'] = dict(invalid['state_scales'])
    invalid['state_scales']['position_scale_km'] = 99.0
    path = tmp_path / 'invalid.pth'
    torch.save(invalid, path)

    with pytest.raises(ValueError, match='position_scale_km disagrees'):
        load_student_checkpoint(path)

    valid_path = tmp_path / 'valid.pth'
    torch.save(_metadata_checkpoint(_model()), valid_path)
    valid = load_student_checkpoint(valid_path)
    with pytest.raises(ValueError, match='architecture conflicts'):
        build_student_model_from_checkpoint(
            valid,
            input_dim=5,
            seq_len=2,
            pred_len=3,
            default_hidden_dim=8,
            device=torch.device('cpu'),
        )


def test_metadata_checkpoint_requires_explicit_normalization_contract(tmp_path):
    invalid = _metadata_checkpoint(_model())
    del invalid['state_scales']
    path = tmp_path / 'missing-scales.pth'
    torch.save(invalid, path)

    with pytest.raises(ValueError, match='missing state_scales/scales'):
        load_student_checkpoint(path)


def test_legacy_raw_state_dict_warns_and_never_guesses_output_scales(tmp_path, monkeypatch):
    raw_path = tmp_path / 'legacy.pth'
    torch.save(_model().state_dict(), raw_path)
    monkeypatch.setattr('predict_student.config.STUDENT_HIDDEN_DIM', 8)

    with pytest.warns(RuntimeWarning, match='Legacy raw student checkpoint'):
        checkpoint = load_student_checkpoint(raw_path)
    assert checkpoint['legacy'] is True

    predictor = StudentPredictor(str(raw_path), device='cpu')
    with pytest.warns(RuntimeWarning, match='Legacy raw student checkpoint'):
        with pytest.raises(ValueError, match='refusing to guess'):
            predictor.load_model(input_dim=6, seq_len=2, pred_len=3)

    explicit_predictor = StudentPredictor(
        str(raw_path),
        device='cpu',
        legacy_representation='normalized',
        legacy_position_scale_km=7.0,
        legacy_velocity_scale_km_s=0.2,
    )
    with pytest.warns(RuntimeWarning, match='Legacy raw student checkpoint'):
        explicit_predictor.load_model(input_dim=6, seq_len=2, pred_len=3)

    assert explicit_predictor._output_representation == 'normalized'
    assert explicit_predictor._state_scales == {
        'position_scale_km': 7.0,
        'velocity_scale_km_s': 0.2,
    }
