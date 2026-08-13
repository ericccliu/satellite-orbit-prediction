"""
模型训练启动脚本
"""

import asyncio
import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.backends import cudnn

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config, logger
from label_contracts import residual_label_contract
from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor
from graph_construction import SatelliteGraphBuilder
from dataset import (
    NumericalLabelContractError,
    SatelliteDataset,
    collate_fn,
    requires_strict_numerical_admission,
)
from model_architecture import SatelliteSTGNN, OrbitalTransformer
from training import SatelliteTrainer
from torch.utils.data import DataLoader

CACHE_PATH = Path("data/processed_satellites.feather")
JSON_CACHE_PATH = Path("data/processed_satellites.json")
CACHE_MANIFEST_PATH = Path("data/processed_satellites.manifest.json")
CACHE_MANIFEST_VERSION = 1
CACHE_LOGICAL_SCHEMA_VERSION = 1
# 包含所有轨道数据数组列 (SGP4基线 + HPOP高精度)
ARRAY_COLUMNS = (
    "positions",
    "velocities",
    "sgp4_positions",
    "sgp4_velocities",
    "hpop_positions",
    "hpop_velocities",
    "numerical_positions",
    "numerical_velocities",
)


class ProcessedCacheValidationError(RuntimeError):
    """A processed cache is stale, incomplete, or inconsistent."""


_CACHE_CONFIG_FIELDS = (
    "USE_HPOP_LABELS",
    "HPOP_BACKEND",
    "HPOP_INCLUDE_J2",
    "HPOP_INCLUDE_DRAG",
    "HPOP_INCLUDE_SRP",
    "HPOP_INCLUDE_THIRD_BODY",
    "HPOP_ATMOSPHERE_MODEL",
    "HPOP_SPACECRAFT_MASS_KG",
    "HPOP_CROSS_SECTION_M2",
    "HPOP_CD",
    "HPOP_INTEGRATOR",
    "HPOP_RTOL",
    "HPOP_ATOL",
    "TOTAL_HOURS",
    "TIME_STEP_HOURS",
    "PROPAGATION_START_UTC",
    "ENABLE_DATA_CLEANING",
    "CLEAN_VELOCITY_RANGE_KM_S",
    "CLEAN_ECC_MAX",
    "STRATA_ALT_BINS",
    "STRATA_INC_BINS",
    "ENABLE_SHELL_IDENTIFICATION",
    "SHELL_CLUSTERING_METHOD",
    "SHELL_DBSCAN_EPS",
    "SHELL_DBSCAN_MIN_SAMPLES",
    "SHELL_KMEANS_N",
    "PLANE_MIN_SATELLITES",
    "MAX_ORBIT_PLANES",
    "ORBIT_PLANE_CLUSTERS",
    "RANDOM_SEED",
    "AUGMENT_DATA",
    "INCLUDE_SPACE_WEATHER_FEATURES",
    "SPACE_WEATHER_FEATURES",
    "COORDINATE_FRAME",
    "TIME_SCALE",
    "GMAT_ROOT",
    "GMAT_EXECUTABLE",
    "GMAT_GRAVITY_DEGREE",
    "GMAT_GRAVITY_ORDER",
    "GMAT_GRAVITY_FILE",
    "GMAT_ATMOSPHERE_MODEL",
    "GMAT_SPACE_WEATHER_MODE",
    "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT",
    "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS",
    "GMAT_REQUIRE_EOP_COVERAGE",
    "GMAT_ALLOW_PREDICTED_SPACE_WEATHER",
    "GMAT_CSSI_SPACE_WEATHER_FILE",
    "GMAT_SCHATTEN_FILE",
    "GMAT_F107",
    "GMAT_F107A",
    "GMAT_MAGNETIC_INDEX",
    "GMAT_INTEGRATOR",
    "GMAT_INITIAL_STEP_SECONDS",
    "GMAT_MINIMUM_STEP_SECONDS",
    "GMAT_MAXIMUM_STEP_SECONDS",
    "GMAT_ACCURACY",
    "GMAT_MAX_STEP_ATTEMPTS",
    "GMAT_RELATIVISTIC_CORRECTION",
    "GMAT_SGP4_POSITION_TOLERANCE_KM",
    "GMAT_SGP4_VELOCITY_TOLERANCE_KM_S",
)


def _training_seed() -> int:
    """Return one validated seed for split, loader, and framework RNGs."""
    return int(getattr(config, 'RANDOM_SEED', 42))


def _split_satellites_by_strata(
    satellites_df: pd.DataFrame,
    stratum_columns=(),
    val_ratio: float = 0.2,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split complete satellites, with singleton fallback.

    A satellite may have more than one row in an augmented/merged frame.  It
    is treated as one split unit, so no satellite can leak into both train and
    validation.  Strata with two or more satellite units receive a local
    validation allocation.  Singleton strata are pooled to guarantee a
    non-empty validation set when at least two satellite units exist.
    """
    if satellites_df is None or satellites_df.empty:
        empty = satellites_df.iloc[0:0].copy() if satellites_df is not None else pd.DataFrame()
        return empty, empty.copy()

    working = satellites_df.copy()
    if 'sat_id' in working.columns:
        raw_keys = working['sat_id']
    else:
        raw_keys = pd.Series(working.index, index=working.index)

    split_keys = []
    for position, value in enumerate(raw_keys.tolist()):
        if value is None or (not isinstance(value, (list, tuple, np.ndarray)) and pd.isna(value)):
            split_keys.append(f'__row_{position}')
        else:
            split_keys.append(str(value))
    working['_split_satellite_key'] = split_keys

    available_columns = [column for column in stratum_columns if column in working.columns]
    unit_records = []
    for satellite_key, group in working.groupby('_split_satellite_key', sort=True):
        if available_columns:
            row = group.iloc[0]
            stratum = tuple(str(row[column]) for column in available_columns)
        else:
            stratum = ('__all__',)
        unit_records.append({'satellite_key': satellite_key, 'stratum': stratum})
    units = pd.DataFrame(unit_records)
    total_units = len(units)
    if total_units < 2:
        return satellites_df.copy(), satellites_df.iloc[0:0].copy()

    ratio = min(max(float(val_ratio), 0.0), 1.0)
    target_val_count = min(
        total_units - 1,
        max(1, int(round(total_units * ratio))),
    )
    rng = np.random.default_rng(_training_seed() if seed is None else int(seed))
    validation_keys = set()
    singleton_keys = []

    for _, group in units.groupby('stratum', sort=True):
        keys = sorted(group['satellite_key'].tolist())
        if len(keys) == 1:
            singleton_keys.extend(keys)
            continue
        local_val_count = min(
            len(keys) - 1,
            max(1, int(round(len(keys) * ratio))),
        )
        selected = rng.permutation(keys)[:local_val_count]
        validation_keys.update(selected.tolist())

    # Singletons cannot be divided locally.  Pool them and select complete
    # satellites globally until the requested validation set is populated.
    if len(validation_keys) < target_val_count:
        candidates = sorted(key for key in singleton_keys if key not in validation_keys)
        if candidates:
            take = min(target_val_count - len(validation_keys), len(candidates))
            validation_keys.update(rng.permutation(candidates)[:take].tolist())

    # Defensive fallback for unusual mixed strata; keep at least one train unit.
    if not validation_keys:
        all_keys = sorted(units['satellite_key'].tolist())
        validation_keys.add(rng.permutation(all_keys)[0])
    if len(validation_keys) >= total_units:
        validation_keys.remove(sorted(validation_keys)[-1])

    validation_mask = working['_split_satellite_key'].isin(validation_keys)
    train_satellites = satellites_df.loc[~validation_mask].copy()
    val_satellites = satellites_df.loc[validation_mask].copy()
    return train_satellites, val_satellites


def _seed_data_loader_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside a DataLoader worker process."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _array_from_feather(value):
    """从Feather缓存恢复数组，确保正确的形状 [T, 3]"""
    if isinstance(value, np.ndarray):
        # PyArrow may restore a nested list as a one-dimensional object array
        # whose elements are three-vectors. Stack those vectors before the
        # legacy flattened-array fallback below.
        if value.dtype == object:
            try:
                value = np.stack(
                    [np.asarray(item, dtype=np.float64) for item in value.tolist()]
                )
            except (TypeError, ValueError):
                value = np.asarray(value.tolist())
        # 如果是1D数组，reshape成[T, 3]
        if value.ndim == 1 and len(value) % 3 == 0:
            return value.reshape(-1, 3)
        return value
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float32)
        # 同样处理1D列表
        if arr.ndim == 1 and len(arr) % 3 == 0:
            return arr.reshape(-1, 3)
        return arr
    return value


def _serialise_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return value
    return value


def _normalise_timestamps(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        return value
    normalised = []
    for item in value:
        try:
            if hasattr(item, "utc_datetime"):
                normalised.append(item.utc_datetime().isoformat())
            elif hasattr(item, "isoformat") and not isinstance(item, str):
                normalised.append(item.isoformat())
            else:
                normalised.append(item)
        except Exception:
            normalised.append(item)
    return normalised


def _json_safe(value):
    """Convert configuration/provenance values to deterministic JSON data."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if isinstance(value, set):
            items = sorted(items, key=str)
        return [_json_safe(item) for item in items]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _canonical_json(value) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _json_sha256(value) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_config_snapshot() -> dict:
    return {
        name: _json_safe(getattr(config, name, None))
        for name in _CACHE_CONFIG_FIELDS
    }


def _cache_gate_snapshot() -> dict:
    return {
        "use_hpop_labels": bool(getattr(config, "USE_HPOP_LABELS", False)),
        "gmat_allow_tle_seeded_experiment": bool(
            getattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", False)
        ),
        "allow_experimental_numerical_labels": bool(
            getattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", False)
        ),
    }


def _tle_sha256(tle_data: dict) -> str:
    records = []
    for satellite_id, lines in sorted(tle_data.items(), key=lambda pair: str(pair[0])):
        records.append(
            {
                "satellite_id": str(satellite_id),
                "lines": [str(line).strip() for line in lines],
            }
        )
    return _json_sha256(records)


def _canonical_utc_timestamp(value) -> tuple[str, datetime]:
    if hasattr(value, "utc_datetime"):
        value = value.utc_datetime()
    try:
        timestamp = pd.Timestamp(value)
    except Exception as exc:
        raise ProcessedCacheValidationError(
            f"invalid cache timestamp {value!r}: {exc}"
        ) from exc
    if pd.isna(timestamp):
        raise ProcessedCacheValidationError("cache timeline contains NaT")
    if timestamp.tzinfo is None:
        raise ProcessedCacheValidationError(
            f"cache timestamp is not explicitly UTC-aware: {value!r}"
        )
    timestamp = timestamp.tz_convert("UTC")
    utc_datetime = timestamp.to_pydatetime().astimezone(timezone.utc)
    canonical = utc_datetime.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return canonical, utc_datetime


def _extract_cache_timeline(df: pd.DataFrame) -> tuple[list[str], list[datetime]]:
    if "timestamps" not in df.columns or df.empty:
        raise ProcessedCacheValidationError("cache has no timestamp timeline")

    reference_strings = None
    reference_datetimes = None
    for row_index, value in df["timestamps"].items():
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if not isinstance(value, (list, tuple)) or not value:
            raise ProcessedCacheValidationError(
                f"cache row {row_index!r} has no timestamp sequence"
            )
        converted = [_canonical_utc_timestamp(item) for item in value]
        strings = [item[0] for item in converted]
        datetimes = [item[1] for item in converted]
        if any(right <= left for left, right in zip(datetimes, datetimes[1:])):
            raise ProcessedCacheValidationError(
                f"cache row {row_index!r} timestamps are not strictly increasing"
            )
        if reference_strings is None:
            reference_strings = strings
            reference_datetimes = datetimes
        elif strings != reference_strings:
            raise ProcessedCacheValidationError(
                "all cached satellites must share one exact UTC timeline"
            )

    expected_steps = int(float(config.TOTAL_HOURS) / float(config.TIME_STEP_HOURS))
    if len(reference_strings) != expected_steps:
        raise ProcessedCacheValidationError(
            "cache timeline length does not match TOTAL_HOURS/TIME_STEP_HOURS: "
            f"{len(reference_strings)} != {expected_steps}"
        )
    expected_step_seconds = float(config.TIME_STEP_HOURS) * 3600.0
    for left, right in zip(reference_datetimes, reference_datetimes[1:]):
        actual_step = (right - left).total_seconds()
        if abs(actual_step - expected_step_seconds) > 1e-3:
            raise ProcessedCacheValidationError(
                "cache timeline cadence does not match TIME_STEP_HOURS: "
                f"{actual_step} != {expected_step_seconds} seconds"
            )
    return reference_strings, reference_datetimes


def _column_values(df: pd.DataFrame, column: str, default: str | None = None) -> list[str]:
    values = []
    if column in df.columns:
        values = sorted(
            {
                str(value).strip().lower()
                for value in df[column].dropna().tolist()
                if str(value).strip()
            }
        )
    if not values and default is not None:
        values = [str(default).strip().lower()]
    return values


def _cache_logical_schema(df: pd.DataFrame, timeline_length: int) -> dict:
    if not {"positions", "velocities", "label_source"}.issubset(df.columns):
        raise ProcessedCacheValidationError(
            "cache is missing positions, velocities, or label_source"
        )
    array_shapes = {}
    for column in ARRAY_COLUMNS:
        if column not in df.columns:
            continue
        shapes = set()
        for row_index, value in df[column].items():
            array = np.asarray(value)
            if array.shape != (timeline_length, 3):
                raise ProcessedCacheValidationError(
                    f"cache row {row_index!r} column {column} has shape "
                    f"{array.shape}, expected {(timeline_length, 3)}"
                )
            if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
                raise ProcessedCacheValidationError(
                    f"cache row {row_index!r} column {column} is not finite numeric state data"
                )
            shapes.add(tuple(array.shape))
        array_shapes[column] = [list(shape) for shape in sorted(shapes)]

    satellite_ids = sorted(str(value) for value in df.index.tolist())
    return {
        "version": CACHE_LOGICAL_SCHEMA_VERSION,
        "columns": sorted(str(column) for column in df.columns),
        "array_shapes": array_shapes,
        "row_count": int(len(df)),
        "satellite_ids_sha256": _json_sha256(satellite_ids),
    }


def _build_cache_manifest(
    df: pd.DataFrame,
    source: dict,
    tle_digest: str,
) -> dict:
    timeline, _ = _extract_cache_timeline(df)
    fingerprints = _column_values(df, "force_model_fingerprint")
    label_sources = _column_values(df, "label_source")
    actual_backends = _column_values(df, "propagator_backend")
    if not actual_backends and label_sources == ["sgp4_absolute"]:
        actual_backends = ["sgp4"]

    return {
        "manifest_version": CACHE_MANIFEST_VERSION,
        "input": {
            "source": _json_safe(source),
            "tle_sha256": str(tle_digest),
        },
        "processing": {
            "config_sha256": _json_sha256(_cache_config_snapshot()),
            "requested_backend": str(getattr(config, "HPOP_BACKEND", "auto")).lower(),
            "gates": _cache_gate_snapshot(),
        },
        "dataset": {
            "label_sources": label_sources,
            "actual_backends": actual_backends,
            "timeline": {
                "scale": "utc",
                "count": len(timeline),
                "start": timeline[0],
                "end": timeline[-1],
                "sha256": _json_sha256(timeline),
            },
            "state_contract": {
                "state_frames": _column_values(
                    df, "state_frame", getattr(config, "COORDINATE_FRAME", "GCRS")
                ),
                "baseline_frames": _column_values(
                    df, "baseline_frame", getattr(config, "COORDINATE_FRAME", "GCRS")
                ),
                "time_scales": _column_values(
                    df, "time_scale", getattr(config, "TIME_SCALE", "UTC")
                ),
                "state_units": _column_values(df, "state_units", "km,km/s"),
            },
            "schema": _cache_logical_schema(df, len(timeline)),
            "force_model_fingerprints": fingerprints,
            "force_model_fingerprint_set_sha256": _json_sha256(fingerprints),
        },
    }


def _is_numerical_label_frame(df: pd.DataFrame) -> bool:
    sources = set(_column_values(df, "label_source"))
    if sources and sources != {"sgp4_absolute"}:
        return True
    return any(
        column in df.columns and df[column].notna().any()
        for column in (
            "hpop_positions",
            "hpop_velocities",
            "numerical_positions",
            "numerical_velocities",
        )
    )


def _validate_cached_label_admission(
    df: pd.DataFrame,
    manifest: dict,
    timeline_datetimes: list[datetime],
) -> None:
    if not _is_numerical_label_frame(df):
        return

    allowed, reason = residual_label_contract(df)
    if not allowed:
        if requires_strict_numerical_admission(df):
            raise NumericalLabelContractError(
                "Cached numerical-label contract rejected; refusing an absolute-label "
                f"downgrade: {reason}"
            )
        raise ProcessedCacheValidationError(
            f"cached residual-label contract rejected: {reason}"
        )
    if bool(getattr(config, "AUGMENT_DATA", False)):
        raise NumericalLabelContractError(
            "AUGMENT_DATA is incompatible with numerical/residual labels because the "
            "current perturbation does not preserve target-baseline physics."
        )

    if not bool(getattr(config, "USE_HPOP_LABELS", False)):
        raise ProcessedCacheValidationError(
            "numerical cache cannot be loaded when USE_HPOP_LABELS=False"
        )
    propagator = DataPreprocessor.get_hpop_propagator()
    if propagator is None:
        raise RuntimeError("configured numerical propagator is unavailable")
    selected_backend = str(propagator.backend_name).strip().lower()
    actual_backends = set(manifest["dataset"]["actual_backends"])
    if actual_backends != {selected_backend}:
        raise ProcessedCacheValidationError(
            "cached backend does not match the backend selected in this runtime: "
            f"{sorted(actual_backends)} != {[selected_backend]}"
        )
    # Cached GMAT labels must still pass live gate and environment coverage
    # checks. A Feather hit is never an admission/preflight bypass.
    propagator.validate_tle_label_generation(timeline_datetimes)


def _load_feather_cache(source: dict, tle_digest: str) -> pd.DataFrame:
    if not CACHE_PATH.exists() or not CACHE_MANIFEST_PATH.exists():
        raise ProcessedCacheValidationError(
            "processed Feather cache and its manifest must both exist"
        )
    try:
        with CACHE_MANIFEST_PATH.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception as exc:
        raise ProcessedCacheValidationError(f"cannot read cache manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ProcessedCacheValidationError("cache manifest must be a JSON object")
    if manifest.get("manifest_version") != CACHE_MANIFEST_VERSION:
        raise ProcessedCacheValidationError(
            f"unsupported cache manifest version {manifest.get('manifest_version')!r}"
        )
    expected_file_digest = str(manifest.get("feather_sha256", ""))
    try:
        actual_file_digest = _file_sha256(CACHE_PATH)
    except OSError as exc:
        raise ProcessedCacheValidationError(
            f"cannot hash Feather cache: {exc}"
        ) from exc
    if not expected_file_digest or actual_file_digest != expected_file_digest:
        raise ProcessedCacheValidationError("Feather content hash does not match its manifest")

    try:
        cached_df = pd.read_feather(CACHE_PATH)
    except Exception as exc:
        raise ProcessedCacheValidationError(f"cannot read Feather cache: {exc}") from exc
    if "satellite_id" not in cached_df.columns:
        raise ProcessedCacheValidationError("Feather cache has no satellite_id column")
    cached_df.set_index("satellite_id", inplace=True)
    for column in ARRAY_COLUMNS:
        if column in cached_df.columns:
            cached_df[column] = cached_df[column].apply(_array_from_feather)

    expected_manifest = _build_cache_manifest(cached_df, source, tle_digest)
    comparable_manifest = dict(manifest)
    comparable_manifest.pop("feather_sha256", None)
    if comparable_manifest != expected_manifest:
        raise ProcessedCacheValidationError(
            "cache manifest does not match current source, TLE, configuration, "
            "timeline, frame/unit contract, schema, or fingerprints"
        )
    _, timeline_datetimes = _extract_cache_timeline(cached_df)
    _validate_cached_label_admission(cached_df, manifest, timeline_datetimes)
    return cached_df


def _write_feather_cache(df: pd.DataFrame, manifest: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        export_df = df.reset_index().rename(columns={"index": "satellite_id"})
        for column in ARRAY_COLUMNS:
            if column in export_df.columns:
                export_df[column] = export_df[column].apply(_serialise_array)
        if "timestamps" in export_df.columns:
            export_df["timestamps"] = export_df["timestamps"].apply(_normalise_timestamps)
        export_df.to_feather(CACHE_PATH)
        persisted_manifest = dict(manifest)
        persisted_manifest["feather_sha256"] = _file_sha256(CACHE_PATH)
        temporary_manifest = CACHE_MANIFEST_PATH.with_suffix(
            CACHE_MANIFEST_PATH.suffix + ".tmp"
        )
        with temporary_manifest.open("w", encoding="utf-8") as handle:
            json.dump(
                persisted_manifest,
                handle,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        os.replace(temporary_manifest, CACHE_MANIFEST_PATH)
        logger.info("\u2713 已保存Feather缓存")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Feather缓存保存失败: %s", exc)


def write_processed_json(df: pd.DataFrame, output_path: Path) -> str:
    """Atomically persist one processed dataset and return its SHA256."""
    if df is None or df.empty:
        raise ValueError("Cannot persist an empty processed dataset")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if "satellite_id" in df.columns:
        export_df = df.copy()
    else:
        export_df = df.reset_index().rename(columns={"index": "satellite_id"})
    for column in ARRAY_COLUMNS:
        if column in export_df.columns:
            export_df[column] = export_df[column].apply(_serialise_array)
    if "timestamps" in export_df.columns:
        export_df["timestamps"] = export_df["timestamps"].apply(_normalise_timestamps)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    export_df.to_json(
        temporary_path,
        orient="records",
        indent=2,
        force_ascii=False,
    )
    os.replace(temporary_path, output_path)
    return _file_sha256(output_path)


def _write_json_cache(df: pd.DataFrame) -> None:
    """Persist processed satellite data as JSON for test fixtures/legacy tooling."""

    try:
        digest = write_processed_json(df, JSON_CACHE_PATH)
        logger.info("\u2713 已保存JSON缓存 (sha256=%s)", digest)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("JSON缓存保存失败: %s", exc)


def _resolve_residual_mode(satellites_df: pd.DataFrame) -> bool:
    """
    根据数据可用性决定是否使用残差模式。
    
    简化逻辑：
    - 有 hpop_positions 且不等于 sgp4_positions → 残差模式
    - 否则 → 绝对模式
    """
    allowed, reason = residual_label_contract(satellites_df)
    if not allowed:
        if requires_strict_numerical_admission(satellites_df):
            raise NumericalLabelContractError(
                "Numerical-label contract rejected; refusing to reinterpret the "
                f"dataset as absolute states: {reason}"
            )
        logger.warning("Residual label contract rejected: %s", reason)
        return False
    
    # 检查 HPOP 和 SGP4 是否有实际差异
    try:
        residual_sum = 0.0
        residual_count = 0
        for _, row in satellites_df.iterrows():
            target = np.asarray(row['positions'], dtype=np.float64)
            baseline = np.asarray(row['sgp4_positions'], dtype=np.float64)
            norms = np.linalg.norm(target - baseline, axis=-1)
            residual_sum += float(norms.sum())
            residual_count += int(norms.size)
        if residual_count == 0:
            raise ValueError("residual label dataset has no state vectors")
        pos_diff = residual_sum / residual_count
        
        if pos_diff <= config.BASELINE_POS_TOL_KM:
            logger.info(
                "Residual contract accepted with a small mean separation %.3g km; "
                "retaining residual representation.",
                pos_diff,
            )
            return True
        
        logger.info("🚀 启用残差学习模式 (HPOP - SGP4)，平均差异=%.2f km", pos_diff)
        return True
    except NumericalLabelContractError:
        raise
    except Exception as exc:
        if requires_strict_numerical_admission(satellites_df):
            raise NumericalLabelContractError(
                f"Unable to validate accepted numerical residual labels: {exc}"
            ) from exc
        logger.warning("残差模式检测失败: %s，使用绝对模式", exc)
        return False

def _log_residual_diagnostics(satellites_df: pd.DataFrame, max_sats: int = 200) -> None:
    """
    输出 HPOP-SGP4 残差统计，帮助判断残差学习难度是否超出当前配置。
    """
    required = {'positions', 'velocities', 'sgp4_positions', 'sgp4_velocities'}
    if satellites_df is None or satellites_df.empty or not required.issubset(set(satellites_df.columns)):
        return

    sampled = satellites_df.head(max_sats)
    pos_norm_chunks = []
    vel_norm_chunks = []

    for _, row in sampled.iterrows():
        try:
            pos = np.asarray(row['positions'], dtype=np.float64)
            vel = np.asarray(row['velocities'], dtype=np.float64)
            base_pos = np.asarray(row['sgp4_positions'], dtype=np.float64)
            base_vel = np.asarray(row['sgp4_velocities'], dtype=np.float64)
            t = min(len(pos), len(vel), len(base_pos), len(base_vel))
            if t <= 0:
                continue
            pos_res = pos[:t] - base_pos[:t]
            vel_res = vel[:t] - base_vel[:t]
            pos_norm_chunks.append(np.linalg.norm(pos_res, axis=-1))
            vel_norm_chunks.append(np.linalg.norm(vel_res, axis=-1))
        except Exception:
            continue

    if not pos_norm_chunks or not vel_norm_chunks:
        return

    pos_norm = np.concatenate(pos_norm_chunks, axis=0)
    vel_norm = np.concatenate(vel_norm_chunks, axis=0)
    pos_p50, pos_p90, pos_p99 = np.percentile(pos_norm, [50, 90, 99])
    vel_p50, vel_p90, vel_p99 = np.percentile(vel_norm, [50, 90, 99])
    pos_mean = float(np.mean(pos_norm))
    vel_mean = float(np.mean(vel_norm))
    pos_max = float(np.max(pos_norm))
    vel_max = float(np.max(vel_norm))

    logger.info(
        "Residual诊断 | 位置范数(km): mean=%.3f p50=%.3f p90=%.3f p99=%.3f max=%.3f | "
        "速度范数(km/s): mean=%.5f p50=%.5f p90=%.5f p99=%.5f max=%.5f",
        pos_mean, pos_p50, pos_p90, pos_p99, pos_max,
        vel_mean, vel_p50, vel_p90, vel_p99, vel_max,
    )

    pos_scale = float(config.SCALE.POS_RESIDUAL_STD)
    vel_scale = float(config.SCALE.VEL_RESIDUAL_STD)

    if bool(getattr(config, "AUTO_RESIDUAL_SCALING", False)):
        q = float(getattr(config, "AUTO_RESIDUAL_QUANTILE", 0.90))
        q = min(max(q, 0.5), 0.999)
        margin = float(getattr(config, "AUTO_RESIDUAL_MARGIN", 1.25))
        margin = max(margin, 1.0)
        pos_range = getattr(config, "AUTO_RESIDUAL_POS_RANGE", (20.0, 300.0))
        vel_range = getattr(config, "AUTO_RESIDUAL_VEL_RANGE", (0.02, 0.30))
        pos_min, pos_max_clip = float(pos_range[0]), float(pos_range[1])
        vel_min, vel_max_clip = float(vel_range[0]), float(vel_range[1])

        pos_q = float(np.percentile(pos_norm, q * 100.0))
        vel_q = float(np.percentile(vel_norm, q * 100.0))
        new_pos_scale = float(np.clip(pos_q * margin, pos_min, pos_max_clip))
        new_vel_scale = float(np.clip(vel_q * margin, vel_min, vel_max_clip))

        change_pos = abs(new_pos_scale - pos_scale) / max(pos_scale, 1e-9)
        change_vel = abs(new_vel_scale - vel_scale) / max(vel_scale, 1e-9)
        if change_pos > 0.05 or change_vel > 0.05:
            config.SCALE.POS_RESIDUAL_STD = new_pos_scale
            config.SCALE.VEL_RESIDUAL_STD = new_vel_scale
            pos_scale = new_pos_scale
            vel_scale = new_vel_scale
            logger.info(
                "AUTO_RESIDUAL_SCALING 已更新残差尺度 | q=%.2f margin=%.2f | "
                "POS_RESIDUAL_STD: %.3f km | VEL_RESIDUAL_STD: %.5f km/s",
                q,
                margin,
                pos_scale,
                vel_scale,
            )

    if pos_p90 > pos_scale * 5 or vel_p90 > vel_scale * 5:
        logger.warning(
            "残差分布明显大于当前归一化尺度（POS_RESIDUAL_STD=%.3f, VEL_RESIDUAL_STD=%.5f）。"
            "建议增大残差尺度或缩短预测窗口/总时间跨度。",
            pos_scale,
            vel_scale,
        )

async def prepare_data(groups=None, tle_file: str = None, max_sats: int = None):
    """准备训练数据
    
    Args:
        groups: 卫星组列表
        tle_file: 本地TLE文件路径
        max_sats: 限制每个组获取的最大卫星数
    """
    logger.info("开始准备训练数据...")
    groups = groups or ["starlink", "oneweb"]
    use_cache = tle_file is None and groups == ["starlink"] and max_sats is None

    tle_dict_all = {}
    if tle_file:
        logger.info("从本地TLE文件加载: %s", tle_file)
        try:
            with open(tle_file, "r", encoding="utf-8") as handle:
                tle_str_local = handle.read()
        except UnicodeDecodeError:
            with open(tle_file, "r", encoding="latin-1") as handle:
                tle_str_local = handle.read()
        tle_dict_local = TLEParser.parse_tle_string(tle_str_local)
        if not tle_dict_local:
            raise RuntimeError("无法解析本地TLE数据")
        tle_dict_all.update(tle_dict_local)
    else:
        client = CelestrakClient()
        for group in groups:
            tle_str = await client.fetch_tle_by_group(group, max_satellites=max_sats)
            if not tle_str:
                logger.warning("无法获取 %s 的TLE数据", group)
                continue
            tle_dict = TLEParser.parse_tle_string(tle_str)
            if not tle_dict:
                logger.warning("无法解析 %s 的TLE数据", group)
                continue
            tle_dict_all.update(tle_dict)

    if not tle_dict_all:
        raise RuntimeError("未获取到任何可用TLE数据")

    logger.info(
        "聚合TLE卫星数: %d 颗（来源: %s）",
        len(tle_dict_all),
        "local file" if tle_file else ",".join(groups),
    )

    cache_source = (
        {
            "kind": "local_tle_file",
            "path": str(Path(tle_file).resolve()),
            "max_sats": max_sats,
        }
        if tle_file
        else {
            "kind": "celestrak_groups",
            "groups": [str(group).lower() for group in groups],
            "max_sats": max_sats,
        }
    )
    tle_digest = _tle_sha256(tle_dict_all)
    if use_cache:
        try:
            cached_df = _load_feather_cache(cache_source, tle_digest)
            logger.info(
                "Validated processed Feather cache (%s satellites)", len(cached_df)
            )
            return cached_df
        except ProcessedCacheValidationError as exc:
            logger.warning(
                "Processed cache rejected; regenerating from current TLE data: %s", exc
            )

    satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_dict_all)
    if satellites_df.empty:
        raise RuntimeError("无法生成ECI序列")

    logger.info("成功处理 %d 颗卫星的数据", len(satellites_df))

    if config.AUGMENT_DATA and _is_numerical_label_frame(satellites_df):
        raise NumericalLabelContractError(
            "AUGMENT_DATA is incompatible with numerical/residual labels because the "
            "current perturbation changes targets without preserving the paired "
            "SGP4 baseline and provenance contract."
        )

    if config.AUGMENT_DATA:
        base_df = satellites_df
        try:
            augmented_df = DataPreprocessor.augment_data(
                satellites_df, perturbation_magnitude=1e-3
            )
            if augmented_df is None or getattr(augmented_df, "empty", True):
                raise ValueError("数据增强结果为空")
            satellites_df = augmented_df
            logger.info("数据增强完成")
        except Exception as exc:
            logger.warning("数据增强失败，回退到原始数据: %s", exc)
            satellites_df = base_df

    for column in ARRAY_COLUMNS:
        if column in satellites_df.columns:
            satellites_df[column] = satellites_df[column].apply(_array_from_feather)

    if _is_numerical_label_frame(satellites_df):
        labels_allowed, label_reason = residual_label_contract(satellites_df)
        if not labels_allowed and requires_strict_numerical_admission(satellites_df):
            raise NumericalLabelContractError(
                "Generated numerical-label contract rejected; refusing to cache or "
                f"train on an absolute-label downgrade: {label_reason}"
            )

    if use_cache or getattr(config, "ALWAYS_WRITE_PROCESSED_CACHE", False):
        manifest = _build_cache_manifest(satellites_df, cache_source, tle_digest)
        _write_feather_cache(satellites_df, manifest)
        _write_json_cache(satellites_df)
    else:
        # 测试依赖 JSON 缓存存在，始终写入以保持兼容
        _write_json_cache(satellites_df)

    return satellites_df

def create_model(num_nodes: int):
    """根据 config.MODEL_ARCHITECTURE 创建模型
    
    支持:
    - 'orbital_transformer': 新版 OrbitalTransformer (并行时空注意力 + DMS解码器)
    - 'stgnn': 旧版 SatelliteSTGNN (GAT + 1D时间卷积 + 自回归解码)
    """
    arch = getattr(config, 'MODEL_ARCHITECTURE', 'stgnn').lower()
    logger.info(f"创建模型，架构: {arch}，节点数: {num_nodes}")
    
    if arch == 'orbital_transformer':
        model = OrbitalTransformer(
            input_dim=config.NODE_FEATURE_DIM,
            hidden_dim=config.HIDDEN_DIM,
            output_dim=6,
            num_nodes=num_nodes,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            num_layers=config.NUM_LAYERS,
            conv_type=getattr(config, 'MODEL_CONV_TYPE', 'GAT'),
            heads=config.HEADS,
            attn_heads=getattr(config, 'OT_ATTN_HEADS', 8),
            edge_attr_dim=config.EDGE_ATTR_DIM,
            dropout=config.DROPOUT,
            decoder_layers=getattr(config, 'OT_DECODER_LAYERS', 2),
            ff_mult=getattr(config, 'OT_FF_MULT', 2.0),
            use_node_embedding=getattr(config, 'OT_USE_NODE_EMBEDDING', True),
            orbital_period_minutes=getattr(config, 'OT_ORBITAL_PERIOD_MIN', 92.0),
        )
    else:
        model = SatelliteSTGNN(
            input_dim=config.NODE_FEATURE_DIM,
            hidden_dim=config.HIDDEN_DIM,
            output_dim=6,
            num_nodes=num_nodes,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            num_layers=config.NUM_LAYERS,
            use_transformer=getattr(config, 'USE_TRANSFORMER', True),
            conv_type=getattr(config, 'MODEL_CONV_TYPE', 'GAT'),
            decoder_output_steps=getattr(config, 'DECODER_OUTPUT_STEPS', 1),
            use_gru=getattr(config, 'USE_GRU_IN_BLOCK', False),
            transformer_layers=getattr(config, 'TRANSFORMER_LAYERS', 2),
            transformer_heads=getattr(config, 'TRANSFORMER_HEADS', 8),
            use_flash_attention=getattr(config, 'USE_FLASH_ATTENTION', True)
        )
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型创建完成 ({arch})，总参数数量: {total_params:,}")
    
    return model

def create_datasets(satellites_df, graph_builder, force_absolute: bool = False):
    """创建训练和验证数据集 - 分层抽样（高度/倾角/轨道面）优先，回退到原方案。

    策略：
    - 若启用 STRATIFIED_SPLIT：按 (plane_id, alt_bin, inc_bin) 形成层，层内做 1−val_ratio/val_ratio 划分
    - 否则：回退为按 plane_id 的 80/20 划分
    - 最终对 train/val 进行 MAX_SATELLITES 上限截断，尽量按层比例抽样
    """
    logger.info("创建数据集...")
    
    # 先不直接截断，先完成分层划分，再在各自集合中按比例截断
    split_mode = getattr(config, 'SPLIT_MODE', 'stratified')
    use_strata = getattr(config, 'STRATIFIED_SPLIT', True) and all(col in satellites_df.columns for col in ('plane_id', 'alt_bin', 'inc_bin'))
    val_ratio = float(getattr(config, 'STRATA_VAL_RATIO', 0.2))
    split_seed = _training_seed()
    residual_scale_fitted = False
    split_group_column = getattr(config, 'SPLIT_GROUP_COLUMN', None)
    if split_group_column is not None:
        split_group_column = str(split_group_column).strip() or None

    def _fit_residual_scales_once(training_frame):
        nonlocal residual_scale_fitted
        if residual_scale_fitted or force_absolute or not bool(config.RESIDUAL_LEARNING):
            return
        _log_residual_diagnostics(training_frame)
        residual_scale_fitted = True

    def _ensure_stratum(df):
        if df is None or len(df) == 0:
            return df
        if 'stratum' not in df.columns and all(c in df.columns for c in ('plane_id','alt_bin','inc_bin')):
            df = df.copy()
            df['stratum'] = list(zip(df['plane_id'], df['alt_bin'], df['inc_bin']))
        return df

    def _cap_by_stratum(df, max_total: int, max_per_stratum: int):
        """按层上限与总上限对卫星集合进行截断。保留相对比例，先层内限，再全局采样。"""
        if df is None or len(df) == 0:
            return df
        df = _ensure_stratum(df)
        groups = []
        if 'stratum' in df.columns:
            for s, grp in df.groupby('stratum'):
                if max_per_stratum and max_per_stratum > 0:
                    take_n = min(len(grp), max_per_stratum)
                    grp_sel = grp.sample(n=take_n, random_state=split_seed) if take_n < len(grp) else grp
                else:
                    grp_sel = grp
                groups.append(grp_sel)
            capped = pd.concat(groups, axis=0) if groups else df
        else:
            capped = df
        if max_total and max_total > 0 and len(capped) > max_total:
            capped = capped.sample(n=max_total, random_state=split_seed)
        return capped

    # 1) 特殊划分模式：壳层留出（shell_holdout）
    explicit_group_split = False
    if split_group_column is not None:
        if split_group_column not in satellites_df.columns:
            raise ValueError(
                f"SPLIT_GROUP_COLUMN={split_group_column!r} is absent from the "
                "processed satellite data"
            )
        if satellites_df[split_group_column].isna().any():
            raise ValueError(
                f"SPLIT_GROUP_COLUMN={split_group_column!r} contains missing values"
            )
        train_satellites, val_satellites = _split_satellites_by_strata(
            satellites_df,
            stratum_columns=(split_group_column,),
            val_ratio=val_ratio,
            seed=split_seed,
        )
        explicit_group_split = True
        logger.info(
            "Categorical satellite split by %s complete: train=%s, val=%s",
            split_group_column,
            len(train_satellites),
            len(val_satellites),
        )

    if (
        not explicit_group_split
        and split_mode == 'shell_holdout'
        and all(col in satellites_df.columns for col in ('alt_bin','inc_bin'))
    ):
        logger.info("使用 SPLIT_MODE=shell_holdout：根据 alt_bin/inc_bin 留出验证集")
        hold_alt = set(getattr(config, 'HOLDOUT_ALT_BINS', []) or [])
        hold_inc = set(getattr(config, 'HOLDOUT_INC_BINS', []) or [])
        mask_val = satellites_df['alt_bin'].isin(hold_alt) | satellites_df['inc_bin'].isin(hold_inc)
        val_satellites = satellites_df[mask_val]
        train_satellites = satellites_df[~mask_val]
        if len(val_satellites) == 0 or len(train_satellites) == 0:
            logger.warning("壳层留出集无法同时保留训练/验证卫星，回退到分层划分")
            split_mode = 'stratified'
        else:
            logger.info(f"壳层留出划分完成：train={len(train_satellites)}, val={len(val_satellites)}")

    # 2) 分层划分
    if explicit_group_split:
        pass
    elif (
        split_mode == 'stratified_shell'
        and 'shell_id' in satellites_df.columns
        and not bool(getattr(config, 'SATELLITE_LEVEL_ISOLATION', True))
    ):
        # 按壳层进行时间顺序划分：每个壳层内前80%时间步训练，后20%验证
        logger.info("使用 SPLIT_MODE=stratified_shell：壳层内时间序列划分")
        train_parts, val_parts = [], []
        min_window = int(config.SEQ_LEN + config.PRED_LEN)
        for shell_id, shell_group in satellites_df.groupby('shell_id'):
            if shell_group.empty:
                continue
            total_steps = len(shell_group.iloc[0]['timestamps'])
            if total_steps < 2 * min_window:
                logger.warning(
                    "壳层 %s 时间步不足以同时满足训练/验证窗口（total=%s, 需要至少=%s），回退到训练集",
                    shell_id,
                    total_steps,
                    2 * min_window,
                )
                train_parts.append(shell_group)
                continue

            split_idx = int(0.8 * total_steps)
            split_idx = max(min_window, min(split_idx, total_steps - min_window))
            if split_idx < min_window or (total_steps - split_idx) < min_window:
                train_parts.append(shell_group)
                continue

            # 壳层内复制两份用于时间裁剪
            train_group = shell_group.copy()
            val_group = shell_group.copy()
            for col in [
                'timestamps',
                'positions',
                'velocities',
                'sgp4_positions',
                'sgp4_velocities',
                'hpop_positions',
                'hpop_velocities',
                'numerical_positions',
                'numerical_velocities',
            ]:
                if col in train_group.columns:
                    train_group[col] = train_group[col].apply(lambda arr: arr[:split_idx])
                if col in val_group.columns:
                    val_group[col] = val_group[col].apply(lambda arr: arr[split_idx:])
            train_parts.append(train_group)
            val_parts.append(val_group)
        train_satellites = pd.concat(train_parts, axis=0) if train_parts else satellites_df
        val_satellites = pd.concat(val_parts, axis=0) if val_parts else satellites_df.iloc[0:0]
        shell_counts_train = train_satellites['shell_id'].value_counts().to_dict()
        shell_counts_val = val_satellites['shell_id'].value_counts().to_dict()
        logger.info(f"壳层划分完成：train shells={shell_counts_train} | val shells={shell_counts_val}")
    elif split_mode != 'shell_holdout' and use_strata and len(satellites_df) >= 2:
        satellites_df = satellites_df.copy()
        stratum_columns = (
            ('shell_id', 'plane_id', 'alt_bin', 'inc_bin')
            if split_mode == 'stratified_shell' and 'shell_id' in satellites_df.columns
            else ('plane_id', 'alt_bin', 'inc_bin')
        )
        satellites_df['stratum'] = list(zip(*(satellites_df[column] for column in stratum_columns)))
        # 分层分布统计与落盘
        try:
            strata_counts = satellites_df.groupby(['alt_bin','inc_bin','plane_id']).size().reset_index(name='count')
            import os
            os.makedirs('logs', exist_ok=True)
            strata_counts.to_csv('logs/strata_counts.csv', index=False)
            logger.info(f"已导出分层计数到 logs/strata_counts.csv，共 {len(strata_counts)} 条")
        except Exception as e:
            logger.warning(f"导出分层计数失败：{e}")
        train_satellites, val_satellites = _split_satellites_by_strata(
            satellites_df,
            stratum_columns=stratum_columns,
            val_ratio=val_ratio,
            seed=split_seed,
        )
        logger.info(f"按分层划分完成：train={len(train_satellites)}, val={len(val_satellites)}，层数={satellites_df['stratum'].nunique()}")
    elif split_mode != 'shell_holdout':
        fallback_strata = ('plane_id',) if 'plane_id' in satellites_df.columns else ()
        train_satellites, val_satellites = _split_satellites_by_strata(
            satellites_df,
            stratum_columns=fallback_strata,
            val_ratio=val_ratio,
            seed=split_seed,
        )
        logger.info(
            "Fallback satellite split complete: train=%s, val=%s",
            len(train_satellites),
            len(val_satellites),
        )
    
    # 壳层平衡采样（下采样到最小样本数，保留极小壳层）
    # 注意：必须在构建 Dataset 之前执行，否则不会生效。
    if split_mode == 'stratified_shell' and getattr(config, 'SHELL_BALANCE_SAMPLING', False):
        def _balance(df):
            if df.empty or 'shell_id' not in df.columns:
                return df
            counts = df['shell_id'].value_counts()
            min_count = counts.min()
            threshold = int(getattr(config, 'SHELL_MIN_SAMPLES_PER_SHELL', 20))
            balanced_groups = []
            for sid, grp in df.groupby('shell_id'):
                if len(grp) <= threshold or len(grp) == min_count:
                    balanced_groups.append(grp)
                else:
                    balanced_groups.append(grp.sample(n=min_count, random_state=split_seed))
            return pd.concat(balanced_groups, axis=0)

        train_satellites = _balance(train_satellites)
        val_satellites = _balance(val_satellites)
        logger.info(
            "壳层平衡后：train=%s | val=%s",
            train_satellites['shell_id'].value_counts().to_dict() if 'shell_id' in train_satellites.columns else {},
            val_satellites['shell_id'].value_counts().to_dict() if 'shell_id' in val_satellites.columns else {},
        )

    # Prefer a deterministic, satellite-disjoint fallback before using a
    # time split. Temporal validation is only needed when satellite-level
    # isolation is impossible.
    if len(val_satellites) == 0:
        fallback_train, fallback_val = _split_satellites_by_strata(
            satellites_df,
            stratum_columns=(),
            val_ratio=val_ratio,
            seed=split_seed,
        )
        if len(fallback_val) > 0:
            train_satellites = fallback_train
            val_satellites = fallback_val
            logger.info(
                "Singleton-strata fallback used satellite-disjoint split: train=%s, val=%s",
                len(train_satellites),
                len(val_satellites),
            )

    # 如果验证集为空（例如只有一个卫星），则按时间分割数据
    if len(val_satellites) == 0:
        logger.info("仅有一个轨道面，按时间分割数据")
        # 按时间分割：前80%时间步用于训练，后20%用于验证
        total_steps = len(satellites_df.iloc[0]['timestamps'])
        min_window = int(config.SEQ_LEN + config.PRED_LEN)
        # 在时间分割模式下也执行节点截断
        max_total = int(getattr(config, 'MAX_NODES_TRAIN', 0) or 0)
        max_per = int(getattr(config, 'MAX_NODES_PER_STRATUM', 0) or 0)
        capped_df = _cap_by_stratum(satellites_df, max_total=max_total, max_per_stratum=max_per)

        if total_steps < 2 * min_window:
            logger.warning(
                "总时间步不足以做时间分割（total=%s, 至少需要=%s），回退到按卫星划分。",
                total_steps,
                2 * min_window,
            )
            if len(capped_df) < 2:
                raise ValueError("卫星数量不足，无法构建训练/验证划分")
            cut = max(1, int(0.8 * len(capped_df)))
            cut = min(cut, len(capped_df) - 1)
            train_sat_fallback = capped_df.iloc[:cut]
            val_sat_fallback = capped_df.iloc[cut:]
            _fit_residual_scales_once(train_sat_fallback)
            train_dataset = SatelliteDataset(
                satellites_df=train_sat_fallback,
                graph_builder=graph_builder,
                seq_len=config.SEQ_LEN,
                pred_len=config.PRED_LEN,
                force_absolute=force_absolute,
            )
            val_dataset = SatelliteDataset(
                satellites_df=val_sat_fallback,
                graph_builder=graph_builder,
                seq_len=config.SEQ_LEN,
                pred_len=config.PRED_LEN,
                force_absolute=force_absolute,
            )
            logger.info(
                "回退划分完成: train_sat=%s, val_sat=%s, train_samples=%s, val_samples=%s",
                len(train_sat_fallback),
                len(val_sat_fallback),
                len(train_dataset),
                len(val_dataset),
            )
        else:
            split_idx = int(0.8 * total_steps)
            split_idx = max(min_window, min(split_idx, total_steps - min_window))

            scale_frame = capped_df.copy()
            for column in (
                'positions', 'velocities', 'sgp4_positions', 'sgp4_velocities',
                'hpop_positions', 'hpop_velocities', 'numerical_positions',
                'numerical_velocities',
            ):
                if column in scale_frame.columns:
                    scale_frame[column] = scale_frame[column].apply(
                        lambda values: values[:split_idx]
                    )
            _fit_residual_scales_once(scale_frame)

            # 创建训练和验证数据集，使用时间分割参数
            train_dataset = SatelliteDataset(
                satellites_df=capped_df,
                graph_builder=graph_builder,
                seq_len=config.SEQ_LEN,
                pred_len=config.PRED_LEN,
                start_step=0,
                end_step=split_idx,
                force_absolute=force_absolute,
            )

            val_dataset = SatelliteDataset(
                satellites_df=capped_df,
                graph_builder=graph_builder,
                seq_len=config.SEQ_LEN,
                pred_len=config.PRED_LEN,
                start_step=split_idx,
                end_step=total_steps,
                force_absolute=force_absolute,
            )

            # 🔍 诊断：检查时间分割的有效性
            logger.info(f"时间分割诊断: total_steps={total_steps}, split_idx={split_idx}, "
                       f"SEQ_LEN={config.SEQ_LEN}, PRED_LEN={config.PRED_LEN}")
            logger.info(f"  train_dataset: start_step=0, end_step={split_idx}, len={len(train_dataset)}")
            logger.info(f"  val_dataset: start_step={split_idx}, end_step={total_steps}, len={len(val_dataset)}")
            
            # ⚠️ 关键检查：验证集需要足够的时间步
            if len(val_dataset) == 0:
                logger.error("❌ 验证集为空！时间分割参数不合理")
                logger.error(f"   可用时间步: {total_steps - split_idx}, 需要: {config.SEQ_LEN + config.PRED_LEN}")
                raise ValueError("验证集为空，无法继续训练")
    else:
        # 训练/验证集合节点截断
        max_total = int(getattr(config, 'MAX_NODES_TRAIN', 0) or 0)
        max_per = int(getattr(config, 'MAX_NODES_PER_STRATUM', 0) or 0)
        train_satellites = _cap_by_stratum(train_satellites, max_total=max_total, max_per_stratum=max_per)
        # 对验证集应用每层上限（总数不上限，除非显式提供 MAX_NODES_VAL）
        max_val_total = int(getattr(config, 'MAX_NODES_VAL', 0) or 0)
        val_satellites = _cap_by_stratum(val_satellites, max_total=max_val_total, max_per_stratum=max_per)
        _fit_residual_scales_once(train_satellites)
        # 创建训练和验证数据集
        train_dataset = SatelliteDataset(
            satellites_df=train_satellites,
            graph_builder=graph_builder,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            force_absolute=force_absolute,
        )
        
        val_dataset = SatelliteDataset(
            satellites_df=val_satellites,
            graph_builder=graph_builder,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            force_absolute=force_absolute,
        )

    train_size = len(train_dataset)
    val_size = len(val_dataset)
    
    logger.info(f"数据集划分: 训练集 {train_size}, 验证集 {val_size}")
    
    # 截断到 MAX_SATELLITES（以样本数近似控制，严格按卫星数控制需在 Dataset 内实现）
    # 这里保留当前实现，主要依赖 Dataset 内部对给定 satellites_df 的采样逻辑
    # 创建DataLoader
    # ⚠️ Windows 修复：num_workers > 0 会导致 multiprocessing EOFError
    # 在 Windows 上强制使用 num_workers=0 避免 spawn 问题
    import platform
    is_windows = platform.system() == 'Windows'
    
    if is_windows:
        train_workers = 0
        val_workers = 0
        logger.info("检测到 Windows 系统，DataLoader 使用 num_workers=0 避免多进程问题")
    else:
        train_workers = min(8, os.cpu_count() or 4)
        val_workers = min(4, os.cpu_count() or 2)
    
    pin_memory = torch.cuda.is_available()
    prefetch_train = int(getattr(config, "DATALOADER_PREFETCH", 4) or 0)
    prefetch_val = max(1, prefetch_train // 2) if prefetch_train else 2
    train_generator = torch.Generator().manual_seed(_training_seed())
    val_generator = torch.Generator().manual_seed(_training_seed() + 1)

    train_loader_kwargs = dict(
        dataset=train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=train_workers,
        pin_memory=pin_memory,
        persistent_workers=train_workers > 0,
        worker_init_fn=_seed_data_loader_worker,
        generator=train_generator,
    )
    if train_workers > 0 and prefetch_train:
        train_loader_kwargs["prefetch_factor"] = prefetch_train

    val_loader_kwargs = dict(
        dataset=val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=val_workers,
        pin_memory=pin_memory,
        persistent_workers=val_workers > 0,
        worker_init_fn=_seed_data_loader_worker,
        generator=val_generator,
    )
    if val_workers > 0 and prefetch_val:
        val_loader_kwargs["prefetch_factor"] = prefetch_val

    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)
    
    return train_loader, val_loader

def setup_training_environment():
    """设置训练环境"""
    seed = _training_seed()
    deterministic = bool(getattr(config, 'DETERMINISTIC_TRAINING', True))
    benchmark = bool(getattr(config, 'CUDNN_BENCHMARK', False))
    if deterministic and benchmark:
        logger.warning("CUDNN_BENCHMARK is disabled because deterministic training is enabled")
        benchmark = False

    # Keep Python, NumPy, PyTorch, worker processes, and CUDA on the same
    # reproducible seed. PYTHONHASHSEED also carries into spawned workers.
    os.environ['PYTHONHASHSEED'] = str(seed)
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cudnn.deterministic = deterministic
    cudnn.benchmark = benchmark
    if hasattr(torch, 'use_deterministic_algorithms'):
        torch.use_deterministic_algorithms(
            deterministic,
            warn_only=bool(getattr(config, 'DETERMINISTIC_WARN_ONLY', True)),
        )
    logger.info(
        "Reproducibility configured: seed=%s deterministic=%s cudnn_benchmark=%s",
        seed,
        deterministic,
        benchmark,
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        precision = getattr(
            config,
            'MATMUL_PRECISION',
            'high' if deterministic else 'medium',
        )
        torch.set_float32_matmul_precision(precision)

    if torch.cuda.is_available():
        accelerated_sdp = bool(
            not deterministic and getattr(config, 'USE_FLASH_ATTENTION', True)
        )
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(accelerated_sdp)
        if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
            torch.backends.cuda.enable_mem_efficient_sdp(accelerated_sdp)
        if hasattr(torch.backends.cuda, 'enable_math_sdp'):
            torch.backends.cuda.enable_math_sdp(True)
        if deterministic:
            logger.info(
                "Deterministic CUDA attention enabled: flash_sdp=False, "
                "mem_efficient_sdp=False, math_sdp=True"
            )
        try:
            gpu_name = torch.cuda.get_device_name(0)
            cc_major, cc_minor = torch.cuda.get_device_capability(0)
            logger.info("CUDA device: %s (compute capability %s.%s)", gpu_name, cc_major, cc_minor)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("读取 CUDA 设备信息失败: %s", exc)

        # Proactively avoid SDPA flash-kernel mismatch on some head dimensions.
        if getattr(config, "USE_TRANSFORMER", True):
            hidden_dim = int(getattr(config, "SMALL_MODEL_DIM", config.HIDDEN_DIM)) if getattr(config, "USE_SMALL_MODEL", False) else int(config.HIDDEN_DIM)
            transformer_dim = hidden_dim * 2
            num_heads = int(getattr(config, "TRANSFORMER_HEADS", 8))
            if num_heads <= 0:
                num_heads = 8
            if transformer_dim % num_heads != 0:
                if getattr(config, "USE_FLASH_ATTENTION", True):
                    logger.warning(
                        "关闭 Flash Attention：transformer_dim=%s 不能整除 num_heads=%s。",
                        transformer_dim,
                        num_heads,
                    )
                config.USE_FLASH_ATTENTION = False
            else:
                head_dim = transformer_dim // num_heads
                if head_dim % 8 != 0 and getattr(config, "USE_FLASH_ATTENTION", True):
                    logger.warning(
                        "关闭 Flash Attention：head_dim=%s 不是 8 的倍数，易触发 No available kernel。",
                        head_dim,
                    )
                    config.USE_FLASH_ATTENTION = False
    
    # 创建模型保存目录
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    logger.info("训练环境设置完成")

async def main():
    """主训练函数"""
    logger.info("=" * 60)
    logger.info("卫星轨道预测模型训练启动")
    logger.info("=" * 60)
    # 命令行参数：支持多分组与本地TLE
    parser = argparse.ArgumentParser(description="训练卫星轨道预测模型")
    parser.add_argument("--groups", nargs="+", default=["starlink", "oneweb"], help="Celestrak 分组名称（可多选）")
    parser.add_argument("--tle-file", type=str, default=None, help="本地TLE文件路径（提供时优先于 --groups）")
    parser.add_argument("--max-sats", type=int, default=None, help="限制每个组获取的最大卫星数（用于快速测试或避免超时）")
    parser.add_argument("--eval-only", action="store_true", help="仅评估已训练的最佳模型，不进行训练")
    parser.add_argument("--max-epochs", type=int, default=None, help="覆盖 config.MAX_EPOCHS 配置")
    parser.add_argument("--total-hours", type=float, default=None, help="覆盖传播总时长（小时），用于受控小实验")
    parser.add_argument("--time-step-hours", type=float, default=None, help="覆盖采样步长（小时）")
    parser.add_argument(
        "--start-time-utc",
        type=str,
        default=None,
        help="固定传播起点（带 UTC 偏移的 ISO-8601，例如 2026-08-09T02:15:00Z）",
    )
    parser.add_argument("--seq-len", type=int, default=None, help="覆盖输入序列长度")
    parser.add_argument("--pred-len", type=int, default=None, help="覆盖固定预测长度")
    parser.add_argument(
        "--full-horizon-only",
        action="store_true",
        help="Discard tail windows shorter than PRED_LEN so every training target has one horizon.",
    )
    parser.add_argument(
        "--split-group-column",
        type=str,
        default=None,
        help=(
            "Use a processed categorical column as the primary satellite split stratum; "
            "multi-constellation benchmarks use constellation_id."
        ),
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default=None,
        help="最佳检查点输出路径；同时在同目录写入 *_final 检查点",
    )
    parser.add_argument("--data-file", type=str, default=None, help="直接使用已处理的数据文件（跳过 TLE 获取和预处理）")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate/validate processed data, write --processed-output, and stop before training.",
    )
    parser.add_argument(
        "--processed-output",
        type=str,
        default=None,
        help="Exact JSON output used with --prepare-only so every model reloads one frozen file.",
    )
    parser.add_argument("--no-hpop", action="store_true", help="禁用 HPOP 高精度传播，使用绝对模式")
    parser.add_argument(
        "--hpop-backend",
        choices=["auto", "poliastro", "simplified", "gmat"],
        default=None,
        help="Select the numerical-label backend; GMAT remains explicitly opt-in.",
    )
    parser.add_argument(
        "--allow-gmat-tle-experiment",
        action="store_true",
        help="Allow TLE-seeded GMAT propagation as an experiment, never precision truth.",
    )
    parser.add_argument(
        "--allow-experimental-numerical-labels",
        action="store_true",
        help="Allow fully-provenanced experimental GMAT labels into residual training.",
    )
    # 模型架构选择
    parser.add_argument("--model-arch", type=str, default=None,
                        choices=["orbital_transformer", "stgnn"],
                        help="模型架构: orbital_transformer (推荐) | stgnn (旧版)")
    # 性能与模型规模相关开关
    parser.add_argument("--amp", dest="amp", action="store_true", help="启用混合精度训练（覆盖 config.USE_MIXED_PRECISION）")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="禁用混合精度训练")
    parser.add_argument("--grad-acc-steps", type=int, default=None, help="梯度累积步数，覆盖 config.GRAD_ACC_STEPS")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖 config.BATCH_SIZE")
    parser.add_argument("--small-model", action="store_true", help="使用小模型隐藏维度 (config.SMALL_MODEL_DIM)")
    # 数据规模与图稀疏度控制
    parser.add_argument("--max-nodes-train", type=int, default=None, help="训练集最大节点数上限，覆盖 config.MAX_NODES_TRAIN")
    parser.add_argument("--max-nodes-per-stratum", type=int, default=None, help="每层最大节点数上限，覆盖 config.MAX_NODES_PER_STRATUM")
    parser.add_argument("--max-nodes-val", type=int, default=None, help="验证集最大节点数上限，覆盖 config.MAX_NODES_VAL")
    parser.add_argument("--graph-strategy", type=str, default=None, choices=["orbital_plane","distance","knn","hybrid","multiscale"], help="覆盖 config.GRAPH_STRATEGY")
    parser.add_argument("--knn-k", type=int, default=None, help="覆盖 config.KNN_K（仅在 graph-strategy=knn 时生效）")
    parser.set_defaults(amp=None)
    args = parser.parse_args()
    
    try:
        setup_training_environment()

        positive_overrides = (
            ('TOTAL_HOURS', args.total_hours),
            ('TIME_STEP_HOURS', args.time_step_hours),
            ('SEQ_LEN', args.seq_len),
            ('PRED_LEN', args.pred_len),
        )
        for field, value in positive_overrides:
            if value is None:
                continue
            if isinstance(value, bool) or float(value) <= 0:
                raise ValueError(f"--{field.lower().replace('_', '-')} must be positive")
            resolved = int(value) if field in {'SEQ_LEN', 'PRED_LEN'} else float(value)
            logger.info("覆盖 %s: %s -> %s", field, getattr(config, field), resolved)
            setattr(config, field, resolved)

        if args.full_horizon_only:
            config.ALLOW_PARTIAL_HORIZON = False
            logger.info("Full-horizon-only training enabled; partial tail windows are discarded")
        if args.split_group_column is not None:
            split_group_column = args.split_group_column.strip()
            if not split_group_column:
                raise ValueError("--split-group-column must not be empty")
            config.SPLIT_GROUP_COLUMN = split_group_column
            logger.info("Primary split group column: %s", split_group_column)
        if args.start_time_utc is not None:
            from data_preprocessing import parse_propagation_start_utc

            fixed_start = parse_propagation_start_utc(args.start_time_utc)
            config.PROPAGATION_START_UTC = fixed_start.isoformat().replace('+00:00', 'Z')
            logger.info("Fixed propagation start configured: %s", config.PROPAGATION_START_UTC)

        # 禁用 HPOP 时切换为绝对模式
        if args.no_hpop:
            config.USE_HPOP_LABELS = False
            config.RESIDUAL_LEARNING = False
            logger.info("🎯 绝对模式已启用 (--no-hpop)")
        if args.hpop_backend is not None:
            if args.no_hpop:
                raise ValueError("--hpop-backend conflicts with --no-hpop")
            config.HPOP_BACKEND = args.hpop_backend
        if args.allow_gmat_tle_experiment:
            config.GMAT_ALLOW_TLE_SEEDED_EXPERIMENT = True
        if args.allow_experimental_numerical_labels:
            config.ALLOW_EXPERIMENTAL_NUMERICAL_LABELS = True
        if (
            not args.data_file
            and bool(getattr(config, 'USE_HPOP_LABELS', False))
            and str(getattr(config, 'HPOP_BACKEND', 'auto')).lower() == 'gmat'
            and not (
                bool(getattr(config, 'GMAT_ALLOW_TLE_SEEDED_EXPERIMENT', False))
                and bool(getattr(config, 'ALLOW_EXPERIMENTAL_NUMERICAL_LABELS', False))
            )
        ):
            raise ValueError(
                "TLE-seeded GMAT training requires both --allow-gmat-tle-experiment "
                "and --allow-experimental-numerical-labels"
            )

        # 模型架构选择
        if args.model_arch:
            config.MODEL_ARCHITECTURE = args.model_arch
            logger.info(f"🚀 模型架构已设置: {args.model_arch}")

        # 准备数据
        if args.data_file:
            logger.info(f"📂 直接加载预处理数据: {args.data_file}")
            satellites_df = pd.read_json(args.data_file)
            logger.info(f"✅ 加载了 {len(satellites_df)} 颗卫星")
        else:
            satellites_df = await prepare_data(args.groups, args.tle_file, args.max_sats)

        # 根据数据自动决定模式
        resolved_residual = _resolve_residual_mode(satellites_df)
        config.RESIDUAL_LEARNING = resolved_residual
        if args.prepare_only:
            if not args.processed_output:
                raise ValueError("--prepare-only requires --processed-output")
            output_path = Path(args.processed_output)
            digest = write_processed_json(satellites_df, output_path)
            logger.info(
                "Prepared dataset frozen at %s (rows=%s, sha256=%s); training skipped",
                output_path,
                len(satellites_df),
                digest,
            )
            return
        if args.processed_output:
            raise ValueError("--processed-output is only valid with --prepare-only")
        if args.eval_only:
            logger.info("进入仅评估模式...")
            # 在评估模式下，我们仍然需要数据集来确定节点数和图结构
            graph_builder = SatelliteGraphBuilder(strategy=config.GRAPH_STRATEGY, max_distance=config.MAX_DISTANCE)
            _, val_loader = create_datasets(
                satellites_df,
                graph_builder,
                force_absolute=not config.RESIDUAL_LEARNING,
            )
            
            num_nodes = len(satellites_df)
            model = create_model(num_nodes)
            
            trainer = SatelliteTrainer(
                model=model,
                train_loader=None,  # 评估模式不需要训练加载器
                val_loader=val_loader,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                max_epochs=1,
                patience=config.PATIENCE
            )
            
            # 🔧 修复：调用评估方法（会自动加载最佳模型）
            val_rmse_real, val_rmse_norm = trainer.evaluate()
            logger.info(f"✅ 评估完成: RMSE={val_rmse_real:.4f} km")
            return

        # 覆盖规模与图策略配置（尽早生效）
        if args.max_nodes_train is not None:
            logger.info(f"覆盖 MAX_NODES_TRAIN: {getattr(config, 'MAX_NODES_TRAIN', None)} -> {args.max_nodes_train}")
            config.MAX_NODES_TRAIN = int(args.max_nodes_train)
        if args.max_nodes_per_stratum is not None:
            logger.info(f"覆盖 MAX_NODES_PER_STRATUM: {getattr(config, 'MAX_NODES_PER_STRATUM', None)} -> {args.max_nodes_per_stratum}")
            config.MAX_NODES_PER_STRATUM = int(args.max_nodes_per_stratum)
        if args.max_nodes_val is not None:
            logger.info(f"覆盖 MAX_NODES_VAL: {getattr(config, 'MAX_NODES_VAL', None)} -> {args.max_nodes_val}")
            config.MAX_NODES_VAL = int(args.max_nodes_val)
        if args.graph_strategy is not None:
            logger.info(f"覆盖 GRAPH_STRATEGY: {config.GRAPH_STRATEGY} -> {args.graph_strategy}")
            config.GRAPH_STRATEGY = args.graph_strategy
        if args.knn_k is not None:
            logger.info(f"覆盖 KNN_K: {config.KNN_K} -> {args.knn_k}")
            config.KNN_K = int(args.knn_k)

        # ⚠️ 关键修复：性能/模型配置必须在 create_datasets/create_model 之前覆盖
        # 否则 --batch-size 不影响 DataLoader、--small-model 不影响模型结构
        if args.batch_size:
            logger.info(f"覆盖批次大小: {config.BATCH_SIZE} -> {args.batch_size}")
            config.BATCH_SIZE = args.batch_size
        if args.grad_acc_steps and args.grad_acc_steps > 0:
            logger.info(f"覆盖梯度累积步数: {config.GRAD_ACC_STEPS} -> {args.grad_acc_steps}")
            config.GRAD_ACC_STEPS = int(args.grad_acc_steps)
        if args.amp is not None:
            logger.info(f"覆盖混合精度: {config.USE_MIXED_PRECISION} -> {bool(args.amp)}")
            config.USE_MIXED_PRECISION = bool(args.amp)
        if args.small_model:
            logger.info(f"启用小模型模式: HIDDEN_DIM {config.HIDDEN_DIM} -> {config.SMALL_MODEL_DIM}")
            config.USE_SMALL_MODEL = True
            config.HIDDEN_DIM = config.SMALL_MODEL_DIM

        # 创建图构建器
        graph_builder = SatelliteGraphBuilder(strategy=config.GRAPH_STRATEGY, max_distance=config.MAX_DISTANCE)
        
        # 创建数据集和DataLoader
        train_loader, val_loader = create_datasets(
            satellites_df,
            graph_builder,
            force_absolute=not config.RESIDUAL_LEARNING,
        )
        
        # 创建模型
        num_nodes = len(satellites_df)
        model = create_model(num_nodes)

        # 创建训练器
        trainer = SatelliteTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            max_epochs=args.max_epochs or config.MAX_EPOCHS,
            patience=config.PATIENCE,
            checkpoint_path=args.output_model,
            final_checkpoint_path=(
                str(
                    Path(args.output_model).with_name(
                        f"{Path(args.output_model).stem}_final{Path(args.output_model).suffix or '.pth'}"
                    )
                )
                if args.output_model else None
            ),
        )
        
        # 开始训练
        logger.info("开始训练...")
        trainer.train()
        logger.info("训练完成！")
        
    except Exception as e:
        logger.error(f"训练过程中发生错误: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    # 运行异步主函数
    asyncio.run(main())
