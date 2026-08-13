"""Compare causal residual baselines on one fixed processed dataset.

The statistical baselines consume only the SGP4 history emitted by the
``tle_only`` dataset contract.  Neural checkpoints are evaluated through the
same ``SatelliteTrainer.validate`` path used during training, so every row uses
the same satellite split, windows, masks, units, and 3-D RMS definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from config import config, logger
from graph_construction import SatelliteGraphBuilder
from train_model import (
    _resolve_residual_mode,
    create_datasets,
    create_model,
    setup_training_environment,
)
from training import SatelliteTrainer


_COMMON_DATA_KEYS = (
    'seq_len',
    'pred_len',
    'time_step_hours',
    'allow_partial_horizon',
    'min_effective_pred_ratio',
    'coordinate_frame',
    'time_scale',
    'state_units',
    'task_mode',
    'input_mode',
    'target_representation',
    'target_source',
    'baseline_source',
    'graph_state_source',
    'input_dim',
    'edge_attr_dim',
    'edge_feature_set',
    'include_range_rate',
    'include_space_weather_features',
    'graph_strategy',
    'max_distance_km',
    'knn_k',
    'incremental_graph_update',
    'split_group_column',
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_spec(value: str) -> tuple[str, Path]:
    """Parse ``NAME=PATH`` while accepting a path-only shorthand."""
    if '=' in value:
        name, raw_path = value.split('=', 1)
    else:
        raw_path = value
        name = Path(value).stem
    name = name.strip()
    path = Path(raw_path.strip())
    if not name or not str(path):
        raise ValueError(f"Invalid checkpoint specification: {value!r}")
    return name, path


def _load_checkpoints(specs: list[str]) -> dict[str, tuple[Path, dict[str, Any]]]:
    checkpoints: dict[str, tuple[Path, dict[str, Any]]] = {}
    for raw_spec in specs:
        name, path = _checkpoint_spec(raw_spec)
        if name in checkpoints:
            raise ValueError(f"Duplicate checkpoint name: {name!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location='cpu')
        if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
            raise ValueError(f"Checkpoint is not a metadata-bearing training checkpoint: {path}")
        checkpoints[name] = (path, checkpoint)
    if not checkpoints:
        raise ValueError("At least one --checkpoint is required")
    return checkpoints


def _data_contract(checkpoint: dict[str, Any]) -> dict[str, Any]:
    contract = checkpoint.get('data_contract') or (checkpoint.get('manifest') or {}).get(
        'data_contract'
    )
    if not isinstance(contract, dict):
        raise ValueError("Checkpoint has no data_contract")
    return contract


def _normalization_contract(checkpoint: dict[str, Any]) -> dict[str, Any]:
    contract = checkpoint.get('normalization') or (checkpoint.get('manifest') or {}).get(
        'normalization'
    )
    if not isinstance(contract, dict):
        raise ValueError("Checkpoint has no normalization contract")
    return contract


def _assert_common_contracts(
    checkpoints: dict[str, tuple[Path, dict[str, Any]]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    first_name, (_, first_checkpoint) = next(iter(checkpoints.items()))
    reference_data = _data_contract(first_checkpoint)
    reference_norm = _normalization_contract(first_checkpoint)
    for name, (_, checkpoint) in checkpoints.items():
        data_contract = _data_contract(checkpoint)
        normalization = _normalization_contract(checkpoint)
        for key in _COMMON_DATA_KEYS:
            if data_contract.get(key) != reference_data.get(key):
                raise ValueError(
                    f"Checkpoint data contract mismatch for {key}: "
                    f"{first_name}={reference_data.get(key)!r}, {name}={data_contract.get(key)!r}"
                )
        for key in ('enabled', 'representation'):
            if normalization.get(key) != reference_norm.get(key):
                raise ValueError(
                    f"Checkpoint normalization mismatch for {key}: "
                    f"{first_name}={reference_norm.get(key)!r}, "
                    f"{name}={normalization.get(key)!r}"
                )
        for key in ('position_scale_km', 'velocity_scale_km_s'):
            if not math.isclose(
                float(normalization.get(key)),
                float(reference_norm.get(key)),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"Checkpoint normalization mismatch for {key}: "
                    f"{first_name}={reference_norm.get(key)!r}, "
                    f"{name}={normalization.get(key)!r}"
                )
    return reference_data, reference_norm


def _configure_data_contract(
    data_contract: dict[str, Any],
    normalization: dict[str, Any],
) -> None:
    if data_contract.get('task_mode') != 'tle_only':
        raise ValueError("Baseline comparison currently requires task_mode='tle_only'")
    if data_contract.get('input_mode') != 'sgp4_absolute':
        raise ValueError("Baseline comparison requires causal SGP4 absolute history")
    if data_contract.get('target_representation') != 'residual':
        raise ValueError("SGP4/mean/Ridge comparison requires residual targets")
    if data_contract.get('allow_partial_horizon') is True:
        raise ValueError(
            "Baseline comparison requires a checkpoint trained with full horizons only"
        )

    config.SEQ_LEN = int(data_contract['seq_len'])
    config.PRED_LEN = int(data_contract['pred_len'])
    config.TIME_STEP_HOURS = float(data_contract['time_step_hours'])
    config.COORDINATE_FRAME = str(data_contract['coordinate_frame'])
    config.TIME_SCALE = str(data_contract['time_scale'])
    config.TASK_MODE = str(data_contract['task_mode'])
    config.MODEL_INPUT_MODE = str(data_contract['input_mode'])
    config.RESIDUAL_LEARNING = True
    config.USE_HPOP_LABELS = True
    config.AUTO_RESIDUAL_SCALING = False
    config.USE_MIXED_PRECISION = False
    # Comparisons must use one identical output dimension. Partial tail windows
    # otherwise give Ridge an inhomogeneous target and overweight short leads.
    config.ALLOW_PARTIAL_HORIZON = False
    config.SCALE.NORMALIZE_STATE = bool(normalization.get('enabled', True))
    config.SCALE.POS_RESIDUAL_STD = float(normalization['position_scale_km'])
    config.SCALE.VEL_RESIDUAL_STD = float(normalization['velocity_scale_km_s'])

    input_normalization = data_contract.get('input_normalization') or {}
    if input_normalization:
        config.SCALE.POS_LEO_MEAN = float(input_normalization['position_scale_km'])
        config.SCALE.VEL_LEO_MEAN = float(input_normalization['velocity_scale_km_s'])

    config.EDGE_FEATURE_SET = str(data_contract['edge_feature_set'])
    config.INCLUDE_RANGE_RATE = bool(data_contract['include_range_rate'])
    config.INCLUDE_SPACE_WEATHER_FEATURES = bool(
        data_contract['include_space_weather_features']
    )
    config.GRAPH_STRATEGY = str(data_contract['graph_strategy'])
    config.MAX_DISTANCE = float(data_contract['max_distance_km'])
    config.KNN_K = int(data_contract['knn_k'])
    config.INCREMENTAL_GRAPH_UPDATE = bool(data_contract['incremental_graph_update'])
    config.SPLIT_GROUP_COLUMN = data_contract.get('split_group_column')
    if data_contract.get('phase_threshold_deg') is not None:
        config.PHASE_THRESHOLD_DEG = float(data_contract['phase_threshold_deg'])
    if data_contract.get('altitude_threshold_km') is not None:
        config.ALTITUDE_THRESHOLD_KM = float(data_contract['altitude_threshold_km'])


def _collect_node_samples(
    dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten each valid satellite/window into one causal regression record."""
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_satellite_ids: list[str] = []
    satellite_ids = _satellite_ids(dataset)
    for sample_index in range(len(dataset)):
        sample = dataset[sample_index]
        x = sample['input_features'].detach().cpu().numpy()
        y = sample['target_features'].detach().cpu().numpy()
        node_mask = sample['node_mask'].detach().cpu().numpy().astype(bool)
        for node_index in np.flatnonzero(node_mask):
            inputs.append(x[:, node_index, :].reshape(-1))
            targets.append(y[:, node_index, :6])
            sample_satellite_ids.append(satellite_ids[node_index])
    if not inputs:
        raise ValueError("Dataset contains no valid node/window records")
    return (
        np.asarray(inputs, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(sample_satellite_ids, dtype=str),
    )


def trajectory_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    position_scale_km: float,
    velocity_scale_km_s: float,
) -> dict[str, Any]:
    """Return the repository's vector RMS plus robust distribution summaries."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] < 6:
        raise ValueError(
            f"Prediction and target must share [samples, horizon, >=6], got "
            f"{prediction.shape} and {target.shape}"
        )
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Prediction and target must contain only finite values")
    error = prediction[..., :6] - target[..., :6]
    position_norm = np.linalg.norm(error[..., :3] * position_scale_km, axis=-1)
    velocity_norm = np.linalg.norm(error[..., 3:6] * velocity_scale_km_s, axis=-1)
    position_rms_by_lead = [
        float(np.sqrt(np.mean(np.square(position_norm[:, lead]))))
        for lead in range(position_norm.shape[1])
    ]
    prefix_steps = sorted(
        {step for step in (1, 3, 6, 12, position_norm.shape[1]) if step <= position_norm.shape[1]}
    )
    return {
        'position_rms_3d_km': float(np.sqrt(np.mean(np.square(position_norm)))),
        'position_mae_3d_km': float(np.mean(position_norm)),
        'position_p95_3d_km': float(np.percentile(position_norm, 95.0)),
        'velocity_rms_3d_km_s': float(np.sqrt(np.mean(np.square(velocity_norm)))),
        'velocity_mae_3d_km_s': float(np.mean(velocity_norm)),
        'velocity_p95_3d_km_s': float(np.percentile(velocity_norm, 95.0)),
        'position_rms_by_lead_km': position_rms_by_lead,
        'position_rms_by_prefix_steps_km': {
            str(step): float(
                np.sqrt(np.mean(np.square(position_norm[:, :step])))
            )
            for step in prefix_steps
        },
        'valid_node_windows': int(prediction.shape[0]),
        'forecast_steps': int(prediction.shape[1]),
    }


def _per_satellite_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    sample_satellite_ids: np.ndarray,
    *,
    position_scale_km: float,
    velocity_scale_km_s: float,
) -> dict[str, dict[str, Any]]:
    sample_satellite_ids = np.asarray(sample_satellite_ids, dtype=str)
    if len(sample_satellite_ids) != len(prediction):
        raise ValueError("Satellite ID count must match the sample count")
    return {
        satellite_id: trajectory_metrics(
            prediction[sample_satellite_ids == satellite_id],
            target[sample_satellite_ids == satellite_id],
            position_scale_km=position_scale_km,
            velocity_scale_km_s=velocity_scale_km_s,
        )
        for satellite_id in sorted(set(sample_satellite_ids.tolist()))
    }


def _constellation_id(satellite_id: str) -> str:
    prefix, separator, _ = str(satellite_id).partition('::')
    return prefix if separator and prefix else 'unassigned'


def _per_constellation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    sample_satellite_ids: np.ndarray,
    *,
    position_scale_km: float,
    velocity_scale_km_s: float,
) -> dict[str, dict[str, Any]]:
    sample_satellite_ids = np.asarray(sample_satellite_ids, dtype=str)
    if len(sample_satellite_ids) != len(prediction):
        raise ValueError("Satellite ID count must match the sample count")
    constellation_ids = np.asarray(
        [_constellation_id(value) for value in sample_satellite_ids], dtype=str
    )
    return {
        constellation_id: trajectory_metrics(
            prediction[constellation_ids == constellation_id],
            target[constellation_ids == constellation_id],
            position_scale_km=position_scale_km,
            velocity_scale_km_s=velocity_scale_km_s,
        )
        for constellation_id in sorted(set(constellation_ids.tolist()))
    }


def _constellation_conditioned_predictions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_satellite_ids: np.ndarray,
    x_val: np.ndarray,
    val_satellite_ids: np.ndarray,
    *,
    ridge_alpha: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Fit independent train-only mean/Ridge baselines for each constellation."""
    train_groups = np.asarray(
        [_constellation_id(value) for value in train_satellite_ids], dtype=str
    )
    val_groups = np.asarray(
        [_constellation_id(value) for value in val_satellite_ids], dtype=str
    )
    mean_prediction = np.empty(
        (len(x_val), *y_train.shape[1:]), dtype=np.float64
    )
    ridge_prediction = np.empty_like(mean_prediction)
    fit_records: dict[str, int] = {}
    for constellation_id in sorted(set(val_groups.tolist())):
        train_mask = train_groups == constellation_id
        val_mask = val_groups == constellation_id
        if not np.any(train_mask):
            raise ValueError(
                f"Validation constellation {constellation_id!r} has no training records"
            )
        fit_records[constellation_id] = int(np.count_nonzero(train_mask))
        mean_prediction[val_mask] = y_train[train_mask].mean(axis=0)
        ridge = Ridge(alpha=float(ridge_alpha), fit_intercept=True, solver='svd')
        ridge.fit(
            x_train[train_mask],
            y_train[train_mask].reshape(np.count_nonzero(train_mask), -1),
        )
        ridge_prediction[val_mask] = ridge.predict(x_val[val_mask]).reshape(
            np.count_nonzero(val_mask), *y_train.shape[1:]
        )
    return mean_prediction, ridge_prediction, fit_records


def _statistical_baselines(
    train_dataset,
    val_dataset,
    *,
    ridge_alpha: float,
) -> dict[str, dict[str, Any]]:
    x_train, y_train, train_satellite_ids = _collect_node_samples(train_dataset)
    x_val, y_val, val_satellite_ids = _collect_node_samples(val_dataset)
    position_scale = float(train_dataset.position_scale)
    velocity_scale = float(train_dataset.velocity_scale)

    zero_prediction = np.zeros_like(y_val)
    mean_residual = np.broadcast_to(y_train.mean(axis=0), y_val.shape).copy()
    ridge = Ridge(alpha=float(ridge_alpha), fit_intercept=True, solver='svd')
    ridge.fit(x_train, y_train.reshape(y_train.shape[0], -1))
    ridge_prediction = ridge.predict(x_val).reshape(y_val.shape)
    (
        constellation_mean_prediction,
        constellation_ridge_prediction,
        constellation_fit_records,
    ) = _constellation_conditioned_predictions(
        x_train,
        y_train,
        train_satellite_ids,
        x_val,
        val_satellite_ids,
        ridge_alpha=ridge_alpha,
    )

    common = {
        'position_scale_km': position_scale,
        'velocity_scale_km_s': velocity_scale,
    }
    predictions = {
        'sgp4_zero_correction': zero_prediction,
        'train_mean_residual': mean_residual,
        'ridge_sgp4_history': ridge_prediction,
        'constellation_mean_residual': constellation_mean_prediction,
        'constellation_ridge_sgp4_history': constellation_ridge_prediction,
    }
    results = {}
    for name, prediction in predictions.items():
        results[name] = trajectory_metrics(prediction, y_val, **common)
        results[name]['per_satellite'] = _per_satellite_metrics(
            prediction,
            y_val,
            val_satellite_ids,
            **common,
        )
        results[name]['per_constellation'] = _per_constellation_metrics(
            prediction,
            y_val,
            val_satellite_ids,
            **common,
        )
    results['ridge_sgp4_history'].update(
        {
            'ridge_alpha': float(ridge_alpha),
            'input_features': int(x_train.shape[1]),
            'fit_records': int(x_train.shape[0]),
        }
    )
    results['constellation_ridge_sgp4_history'].update(
        {
            'ridge_alpha': float(ridge_alpha),
            'input_features': int(x_train.shape[1]),
            'fit_records_by_constellation': constellation_fit_records,
        }
    )
    return results


def _collect_neural_samples(
    trainer: SatelliteTrainer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect full-horizon normalized predictions with stable node identities."""
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sample_satellite_ids: list[str] = []
    satellite_ids = _satellite_ids(trainer.val_loader.dataset)
    original_pred_len = trainer.model.pred_len
    trainer.model.pred_len = trainer.full_pred_len or original_pred_len
    trainer.model.eval()
    try:
        with torch.inference_mode():
            for batch in trainer.val_loader:
                (
                    x,
                    y,
                    _,
                    _,
                    horizon_mask,
                    node_mask,
                    edge_index_seq,
                    edge_attr_seq,
                ) = trainer._prepare_batch(batch)
                prediction = trainer.model(x, edge_index_seq, edge_attr_seq, node_mask)
                steps = min(prediction.size(1), y.size(1))
                prediction = prediction[:, :steps, :, :6]
                y = y[:, :steps, :, :6]
                for batch_index in range(prediction.size(0)):
                    if horizon_mask is not None and not bool(
                        horizon_mask[batch_index, :steps].all().item()
                    ):
                        raise ValueError(
                            "Neural comparison encountered a partial target horizon"
                        )
                    for node_index in range(prediction.size(2)):
                        if node_mask is not None and not bool(
                            node_mask[batch_index, node_index].item()
                        ):
                            continue
                        if node_index >= len(satellite_ids):
                            raise ValueError("Batch node index has no satellite identity")
                        predictions.append(
                            prediction[batch_index, :, node_index].detach().cpu().numpy()
                        )
                        targets.append(y[batch_index, :, node_index].detach().cpu().numpy())
                        sample_satellite_ids.append(satellite_ids[node_index])
    finally:
        trainer.model.pred_len = original_pred_len
    if not predictions:
        raise ValueError("Neural validation produced no valid node/window records")
    return (
        np.asarray(predictions, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(sample_satellite_ids, dtype=str),
    )


def _configure_model(checkpoint: dict[str, Any]) -> None:
    summary = checkpoint.get('model_summary') or (checkpoint.get('manifest') or {}).get(
        'model'
    )
    if not isinstance(summary, dict):
        raise ValueError("Checkpoint has no model summary")
    model_type = str(summary.get('model_type', '')).lower()
    if model_type == 'orbitaltransformer':
        config.MODEL_ARCHITECTURE = 'orbital_transformer'
        config.OT_USE_NODE_EMBEDDING = bool(summary.get('use_node_embedding', False))
        config.OT_ORBITAL_PERIOD_MIN = float(summary.get('orbital_period_minutes', 92.0))
    elif model_type == 'satellitestgnn':
        config.MODEL_ARCHITECTURE = 'stgnn'
        config.USE_TRANSFORMER = bool(summary.get('use_transformer', True))
        config.USE_HIERARCHICAL_DECODER = bool(
            summary.get('use_hierarchical_decoder', False)
        )
        conv_types = summary.get('conv_types') or []
        if conv_types:
            config.MODEL_CONV_TYPE = str(conv_types[0])
    else:
        raise ValueError(f"Unsupported checkpoint model_type={summary.get('model_type')!r}")
    config.HIDDEN_DIM = int(summary['hidden_dim'])
    config.NUM_LAYERS = int(summary['num_layers'])


def _evaluate_neural_checkpoint(
    checkpoint: dict[str, Any],
    path: Path,
    train_loader,
    val_loader,
    *,
    num_nodes: int,
    device: torch.device,
) -> dict[str, Any]:
    _configure_model(checkpoint)
    model = create_model(num_nodes)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    trainer = SatelliteTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=1,
        patience=1,
    )
    trainer._validate_checkpoint_contract(checkpoint, str(path))
    started = time.perf_counter()
    position_rms, normalized_rms, metrics = trainer.validate(force_full_horizon=True)
    elapsed = time.perf_counter() - started
    prediction, target, sample_satellite_ids = _collect_neural_samples(trainer)
    dataset = val_loader.dataset
    distribution_metrics = trajectory_metrics(
        prediction,
        target,
        position_scale_km=float(dataset.position_scale),
        velocity_scale_km_s=float(dataset.velocity_scale),
    )
    if not math.isclose(
        distribution_metrics['position_rms_3d_km'],
        float(position_rms),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ):
        raise RuntimeError(
            "Neural metric collection disagrees with SatelliteTrainer.validate: "
            f"collected={distribution_metrics['position_rms_3d_km']}, trainer={position_rms}"
        )
    summary = checkpoint.get('model_summary') or {}
    result = dict(distribution_metrics)
    result.update({
        'normalized_component_rms': float(normalized_rms),
        'saved_best_position_rms_3d_km': float(checkpoint.get('best_rmse', math.nan)),
        'checkpoint_epoch': int(checkpoint.get('epoch', -1)),
        'parameter_count': int(summary.get('total_params', sum(p.numel() for p in model.parameters()))),
        'evaluation_seconds': float(elapsed),
        'per_satellite': _per_satellite_metrics(
            prediction,
            target,
            sample_satellite_ids,
            position_scale_km=float(dataset.position_scale),
            velocity_scale_km_s=float(dataset.velocity_scale),
        ),
        'per_constellation': _per_constellation_metrics(
            prediction,
            target,
            sample_satellite_ids,
            position_scale_km=float(dataset.position_scale),
            velocity_scale_km_s=float(dataset.velocity_scale),
        ),
    })
    for key, value in metrics.items():
        if key.startswith('rmse@'):
            result[f'position_{key}_km'] = float(value)
    del trainer, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def _satellite_ids(dataset) -> list[str]:
    frame = dataset.satellites_df
    for column in ('satellite_id', 'sat_id'):
        if column in frame.columns:
            return [str(value) for value in frame[column].tolist()]
    return [str(value) for value in frame.index.tolist()]


def _satellite_residual_diagnostics(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Describe label-minus-SGP4 difficulty before overlapping-window weighting."""
    diagnostics: dict[str, dict[str, Any]] = {}
    for row_index, row in frame.iterrows():
        satellite_id = str(
            row.get('satellite_id', row.get('sat_id', row_index))
        )
        target_position = np.asarray(row['positions'], dtype=np.float64)
        target_velocity = np.asarray(row['velocities'], dtype=np.float64)
        baseline_position = np.asarray(row['sgp4_positions'], dtype=np.float64)
        baseline_velocity = np.asarray(row['sgp4_velocities'], dtype=np.float64)
        steps = min(
            len(target_position),
            len(target_velocity),
            len(baseline_position),
            len(baseline_velocity),
        )
        if steps <= 0:
            raise ValueError(f"Satellite {satellite_id!r} has no aligned state vectors")
        position_norm = np.linalg.norm(
            target_position[:steps] - baseline_position[:steps], axis=-1
        )
        velocity_norm = np.linalg.norm(
            target_velocity[:steps] - baseline_velocity[:steps], axis=-1
        )
        if not np.isfinite(position_norm).all() or not np.isfinite(velocity_norm).all():
            raise ValueError(f"Satellite {satellite_id!r} residuals are non-finite")
        diagnostics[satellite_id] = {
            'steps': int(steps),
            'position_rms_3d_km': float(np.sqrt(np.mean(np.square(position_norm)))),
            'position_p95_3d_km': float(np.percentile(position_norm, 95.0)),
            'velocity_rms_3d_km_s': float(np.sqrt(np.mean(np.square(velocity_norm)))),
            'inclination_deg': float(row['inclination']) if pd.notna(row.get('inclination')) else None,
            'eccentricity': float(row['eccentricity']) if pd.notna(row.get('eccentricity')) else None,
            'tle_bstar': float(row['tle_bstar']) if pd.notna(row.get('tle_bstar')) else None,
        }
    return diagnostics


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    checkpoints = _load_checkpoints(args.checkpoint)
    data_contract, normalization = _assert_common_contracts(checkpoints)

    if data_contract.get('target_source') == 'gmat_tle_experimental':
        if not (args.allow_gmat_tle_experiment and args.allow_experimental_numerical_labels):
            raise ValueError(
                "Experimental GMAT labels require both explicit --allow-* gates"
            )
        config.HPOP_BACKEND = 'gmat'
        config.GMAT_ALLOW_TLE_SEEDED_EXPERIMENT = True
        config.ALLOW_EXPERIMENTAL_NUMERICAL_LABELS = True

    _configure_data_contract(data_contract, normalization)
    setup_training_environment()

    data_path = Path(args.data_file)
    if not data_path.is_file():
        raise FileNotFoundError(f"Processed data file does not exist: {data_path}")
    frame = pd.read_json(data_path)
    if frame.empty:
        raise ValueError("Processed data file is empty")
    if not _resolve_residual_mode(frame):
        raise ValueError("Processed data was not admitted as a residual-label dataset")

    graph_builder = SatelliteGraphBuilder(
        strategy=config.GRAPH_STRATEGY,
        max_distance=config.MAX_DISTANCE,
    )
    train_loader, val_loader = create_datasets(frame, graph_builder, force_absolute=False)
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    training_satellites = _satellite_ids(train_dataset)
    validation_satellites = _satellite_ids(val_dataset)

    results = _statistical_baselines(
        train_dataset,
        val_dataset,
        ridge_alpha=args.ridge_alpha,
    )
    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available() else
        'cpu' if args.device == 'auto' else args.device
    )
    for name, (path, checkpoint) in checkpoints.items():
        results[name] = _evaluate_neural_checkpoint(
            checkpoint,
            path,
            train_loader,
            val_loader,
            num_nodes=len(frame),
            device=device,
        )

    sgp4_rms = results['sgp4_zero_correction']['position_rms_3d_km']
    for result in results.values():
        position_rms = float(result['position_rms_3d_km'])
        result['delta_vs_sgp4_position_rms_km'] = position_rms - sgp4_rms
        result['skill_vs_sgp4'] = 1.0 - position_rms / sgp4_rms
        result['skill_vs_sgp4_by_prefix_steps'] = {
            step: (
                1.0
                - float(prefix_rms)
                / float(
                    results['sgp4_zero_correction'][
                        'position_rms_by_prefix_steps_km'
                    ][step]
                )
            )
            for step, prefix_rms in result[
                'position_rms_by_prefix_steps_km'
            ].items()
        }
        for constellation_id, constellation_result in result.get(
            'per_constellation', {}
        ).items():
            baseline_result = results['sgp4_zero_correction'][
                'per_constellation'
            ][constellation_id]
            baseline_rms = float(baseline_result['position_rms_3d_km'])
            candidate_rms = float(constellation_result['position_rms_3d_km'])
            constellation_result['delta_vs_sgp4_position_rms_km'] = (
                candidate_rms - baseline_rms
            )
            constellation_result['skill_vs_sgp4'] = (
                1.0 - candidate_rms / baseline_rms if baseline_rms > 0.0 else None
            )

    training_constellation_counts = dict(
        sorted(Counter(_constellation_id(value) for value in training_satellites).items())
    )
    validation_constellation_counts = dict(
        sorted(Counter(_constellation_id(value) for value in validation_satellites).items())
    )

    comparison = {
        'schema_version': 2,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': (
            'TLE-seeded GMAT propagation-surrogate comparison; not independent orbit truth'
        ),
        'data_file': str(data_path),
        'data_file_sha256': _file_sha256(data_path),
        'source_tle': (
            {
                'path': str(Path(args.source_tle)),
                'sha256': _file_sha256(Path(args.source_tle)),
            }
            if args.source_tle else None
        ),
        'selection_manifest': (
            {
                'path': str(Path(args.selection_manifest)),
                'sha256': _file_sha256(Path(args.selection_manifest)),
            }
            if args.selection_manifest else None
        ),
        'checkpoints': {
            name: {
                'path': str(path),
                'sha256': _file_sha256(path),
                'checkpoint_version': checkpoint.get('checkpoint_version'),
                'epoch': checkpoint.get('epoch'),
            }
            for name, (path, checkpoint) in checkpoints.items()
        },
        'data_contract': data_contract,
        'normalization': normalization,
        'split': {
            'horizon_policy': 'full_horizon_only',
            'training_satellites': training_satellites,
            'validation_satellites': validation_satellites,
            'training_constellation_counts': training_constellation_counts,
            'validation_constellation_counts': validation_constellation_counts,
            'training_windows': len(train_dataset),
            'validation_windows': len(val_dataset),
        },
        'satellite_residual_diagnostics': _satellite_residual_diagnostics(frame),
        'ridge_alpha': float(args.ridge_alpha),
        'results': results,
    }
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare SGP4, train-only statistical baselines, and trained checkpoints"
    )
    parser.add_argument('--data-file', required=True, help='Fixed processed JSON dataset')
    parser.add_argument('--source-tle', help='Optional source TLE recorded and hashed in output')
    parser.add_argument(
        '--selection-manifest',
        help='Optional deterministic TLE selection manifest recorded and hashed in output',
    )
    parser.add_argument(
        '--checkpoint',
        action='append',
        required=True,
        help='Repeatable NAME=PATH checkpoint specification',
    )
    parser.add_argument('--ridge-alpha', type=float, default=1.0)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output', required=True, help='JSON comparison output')
    parser.add_argument('--allow-gmat-tle-experiment', action='store_true')
    parser.add_argument('--allow-experimental-numerical-labels', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.ridge_alpha) or args.ridge_alpha < 0:
        parser.error('--ridge-alpha must be finite and non-negative')

    comparison = run_comparison(args)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    logger.info("Baseline comparison written to %s", output_path)
    for name, result in sorted(
        comparison['results'].items(),
        key=lambda item: item[1]['position_rms_3d_km'],
    ):
        logger.info(
            "%s | position RMS=%.6f km | delta vs SGP4=%+.6f km | skill=%+.4f",
            name,
            result['position_rms_3d_km'],
            result['delta_vs_sgp4_position_rms_km'],
            result['skill_vs_sgp4'],
        )


if __name__ == '__main__':
    main()
