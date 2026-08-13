"""Offline contract tests for the constellation prediction CLI wrapper."""

import math

import numpy as np
import pandas as pd
import pytest

from predict_constellation import ConstellationPredictor


class _FakeService:
    def __init__(
        self,
        *,
        pred_len: int = 4,
        seq_len: int = 2,
        time_step_hours: float = 0.1,
        predictions=None,
        error=None,
    ):
        self._model_pred_len = pred_len
        self._model_seq_len = seq_len
        self._data_contract = {'time_step_hours': time_step_hours}
        self.predictions = predictions or {}
        self.error = error
        self.calls = []

    def predict_orbits(self, *, satellite_ids, prediction_horizon):
        self.calls.append((tuple(satellite_ids), prediction_horizon))
        if self.error is not None:
            raise self.error
        return {
            satellite_id: {'mean_trajectory': self.predictions[satellite_id]}
            for satellite_id in satellite_ids
            if satellite_id in self.predictions
        }


def _predictor(service: _FakeService) -> ConstellationPredictor:
    predictor = ConstellationPredictor(batch_size=2, device='cpu')
    predictor.service = service
    return predictor


def _satellites() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'positions': [np.zeros((4, 3), dtype=np.float32)],
            'velocities': [np.zeros((4, 3), dtype=np.float32)],
            'timestamps': [np.array(['t0', 't1', 't2', 't3'], dtype=object)],
        },
        index=['SAT-1'],
    )


def test_default_horizon_comes_from_loaded_checkpoint_not_config():
    service = _FakeService(pred_len=4, predictions={'SAT-1': np.zeros((4, 6))})
    predictor = _predictor(service)

    result = predictor.predict_batch(['SAT-1'])

    assert result['SAT-1'].shape == (4, 6)
    assert service.calls == [(('SAT-1',), 4)]


def test_time_step_comes_from_loaded_checkpoint_contract():
    predictor = _predictor(_FakeService(time_step_hours=0.25))

    assert predictor._checkpoint_time_step_hours() == pytest.approx(0.25)


def test_horizon_larger_than_checkpoint_is_rejected_before_service_call():
    service = _FakeService(pred_len=4)
    predictor = _predictor(service)

    with pytest.raises(ValueError, match='checkpoint_pred_len=4'):
        predictor.predict_batch(['SAT-1'], prediction_horizon=5)

    assert service.calls == []


def test_service_request_errors_propagate_from_constellation_cli(monkeypatch, tmp_path):
    predictor = _predictor(_FakeService(error=ValueError('invalid service request')))
    monkeypatch.setattr(predictor, 'load_constellation_data', lambda *_: _satellites())
    output_file = tmp_path / 'should-not-exist.json'

    with pytest.raises(ValueError, match='invalid service request'):
        predictor.predict_constellation(['mock'], output_file=str(output_file), output_format='json')

    assert not output_file.exists()


def test_zero_satellites_and_empty_predictions_never_write_an_empty_output(monkeypatch, tmp_path):
    predictor = _predictor(_FakeService())
    output_file = tmp_path / 'empty.json'

    monkeypatch.setattr(predictor, 'load_constellation_data', lambda *_: pd.DataFrame())
    with pytest.raises(RuntimeError, match='拒绝执行预测或写入空结果文件'):
        predictor.predict_constellation(['mock'], output_file=str(output_file), output_format='json')
    assert not output_file.exists()

    monkeypatch.setattr(predictor, 'load_constellation_data', lambda *_: _satellites())
    with pytest.raises(RuntimeError, match='没有生成任何有效预测'):
        predictor.predict_constellation(['mock'], output_file=str(output_file), output_format='json')
    assert not output_file.exists()


def test_result_metrics_are_training_compatible_rms_3d_with_legacy_aliases():
    predictor = _predictor(_FakeService(pred_len=2, seq_len=2))
    trajectory = np.array(
        [
            [3.0, 4.0, 0.0, 0.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    results = predictor._build_results_dataframe({'SAT-1': trajectory}, _satellites(), 2)

    expected = math.sqrt(25.0 / 2.0)
    row = results.iloc[0]
    assert row['rms_3d_position_km'] == pytest.approx(expected)
    assert row['rms_3d_velocity_km_s'] == pytest.approx(expected)
    assert row['position_rmse_km'] == pytest.approx(expected)
    assert row['velocity_rmse_km_s'] == pytest.approx(expected)
    assert row['prediction_steps'] == 2


def test_position_only_outputs_do_not_fabricate_zero_velocities():
    predictor = _predictor(_FakeService(pred_len=2, seq_len=2))
    trajectory = np.zeros((2, 3), dtype=np.float32)

    results = predictor._build_results_dataframe({'SAT-1': trajectory}, _satellites(), 2)

    row = results.iloc[0]
    assert row['predicted_velocities'] is None
    assert math.isnan(row['rms_3d_velocity_km_s'])


def test_direct_empty_save_is_rejected(tmp_path):
    predictor = _predictor(_FakeService())
    output_file = tmp_path / 'empty.json'

    with pytest.raises(ValueError, match='拒绝写入空结果文件'):
        predictor._save_results(pd.DataFrame(), str(output_file), 'json')

    assert not output_file.exists()
