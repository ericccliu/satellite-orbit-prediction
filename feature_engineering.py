"""
Feature engineering utilities (space weather, RTN helpers, etc.).
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import pandas as pd
from functools import lru_cache
from typing import Iterable, List, Sequence

import numpy as np

from config import logger

try:
    import geomagindices  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    geomagindices = None


SPACE_WEATHER_COLUMNS = ("f107", "Ap")


def _to_datetime(value) -> datetime:
    """
    Convert various timestamp objects (Skyfield Time, astropy Time, pandas Timestamp, etc.)
    into naive UTC datetimes. Invalid timestamps are rejected rather than being
    replaced with wall-clock time, which would leak a different forecast origin.
    """
    def as_naive_utc(out: datetime) -> datetime:
        if out.tzinfo is not None:
            out = out.astimezone(timezone.utc).replace(tzinfo=None)
        return out

    # Skyfield Time
    if hasattr(value, "utc_datetime"):
        try:
            return as_naive_utc(value.utc_datetime())
        except Exception:
            pass

    # Astropy Time
    if hasattr(value, "to_datetime"):
        try:
            out = value.to_datetime()
            if isinstance(out, datetime):
                return as_naive_utc(out)
            return as_naive_utc(datetime.fromisoformat(str(out)))
        except Exception:
            pass

    # pandas / numpy timestamp
    for attr in ("to_pydatetime", "to_pandas"):
        if hasattr(value, attr):
            try:
                out = getattr(value, attr)()
                if isinstance(out, datetime):
                    return as_naive_utc(out)
            except Exception:
                continue

    # plain datetime
    if isinstance(value, datetime):
        return as_naive_utc(value)

    # ISO string
    if isinstance(value, str):
        try:
            return as_naive_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except Exception:
            logger.debug("Failed to parse ISO timestamp: %s", value)

    raise ValueError(f"Unsupported or invalid UTC timestamp: {value!r}")


def get_space_weather_features(
    time_stamps: Sequence,
    feature_names: Sequence[str] | None = None,
) -> np.ndarray:
    """
    Fetch F10.7 / Ap geomagnetic indices aligned to the provided timeline.

    Args:
        time_stamps: Sequence of times aligned with the dataset timeline.
        feature_names: Subset/ordering of features to return. Defaults to SPACE_WEATHER_COLUMNS.

    Returns:
        np.ndarray with shape [T, len(feature_names)].
    """
    feature_names = tuple(feature_names) if feature_names else SPACE_WEATHER_COLUMNS
    num_features = len(feature_names)
    if not time_stamps:
        return np.zeros((0, num_features), dtype=np.float32)

    datetimes = [_to_datetime(ts) for ts in time_stamps]

    # 尝试从缓存命中（仅在启用缓存并已有文件时）
    from config import config
    tol_minutes = getattr(config, 'SPACE_WEATHER_NEAREST_MINUTES_TOL', 120)
    cached_df = None
    if getattr(config, 'ENABLE_SPACE_WEATHER_CACHE', False):
        cached_df = _load_space_weather_cache()
        if cached_df is not None and not cached_df.empty and not getattr(config, 'SPACE_WEATHER_FORCE_REFRESH', False):
            idx = cached_df['timestamp']
            import numpy as _np
            # 最近邻抽取，不要求全覆盖：缺失时间点将补请求
            selected_rows = []
            missing_datetimes = []
            for dt in datetimes:
                diffs = _np.abs((idx - dt).values.astype('timedelta64[m]') / _np.timedelta64(1, 'm'))
                if diffs.min() <= tol_minutes:
                    nearest_i = diffs.argmin()
                    selected_rows.append(cached_df.iloc[nearest_i])
                else:
                    missing_datetimes.append(dt)
            if len(missing_datetimes) == 0 and selected_rows:
                cache_slice = pd.DataFrame(selected_rows)
                cache_slice = cache_slice.set_index('timestamp')
                cache_slice = cache_slice.reindex(columns=feature_names)
                cache_slice = cache_slice.fillna(method='ffill').fillna(method='bfill')
                features = cache_slice.to_numpy(dtype=np.float32, copy=False)
                if features.shape[1] != num_features:
                    pad = num_features - features.shape[1]
                    if pad > 0:
                        features = np.concatenate([features, np.zeros((features.shape[0], pad), dtype=np.float32)], axis=1)
                logger.info("✓ Space weather features fully served from cache (rows=%d)", len(cache_slice))
                return features
            elif selected_rows:
                # 部分命中：先用缓存，缺失补零或后续拼接
                cache_slice = pd.DataFrame(selected_rows)
                cache_slice = cache_slice.set_index('timestamp')
                cache_slice = cache_slice.reindex(columns=feature_names)
                cache_slice = cache_slice.fillna(method='ffill').fillna(method='bfill')
                cache_features = cache_slice.to_numpy(dtype=np.float32, copy=False)
            else:
                cache_features = None
        else:
            cache_features = None
    else:
        cache_features = None

    if geomagindices is None:  # pragma: no cover - optional dependency
        logger.warning(
            "geomagindices not installed; space weather features will be zero-filled."
        )
        return np.zeros((len(datetimes), num_features), dtype=np.float32)

    try:
        # 兼容不同版本 geomagindices：新版本可能不支持 smooth 参数
        # 注意：_fetch_geomag_block 需要 tuple 参数以支持 lru_cache 哈希
        datetimes_tuple = tuple(datetimes)
        try:
            df = _fetch_geomag_block(datetimes_tuple)
        except TypeError:
            df = _fetch_geomag_block(datetimes_tuple)
        available_cols = [col for col in feature_names if col in df.columns]
        if len(available_cols) != num_features:
            missing = set(feature_names) - set(available_cols)
            logger.warning(
                "Requested space weather columns %s missing from source; zero-filling missing entries.",
                ", ".join(sorted(missing)),
            )

        # 去除重复列（滚动平滑可能添加重复名或导致 index 非唯一）
        df = df.loc[:, ~df.columns.duplicated()]
        # 仅保留需要的列
        df = df.reindex(columns=feature_names)
        df = df.fillna(method="ffill").fillna(method="bfill")
        features = df.to_numpy(dtype=np.float32, copy=False)
        if features.shape[1] != num_features:
            pad = num_features - features.shape[1]
            if pad > 0:
                features = np.concatenate(
                    [features, np.zeros((features.shape[0], pad), dtype=np.float32)], axis=1
                )
        # 持久化缓存（仅保存成功获取的数据）
        try:
            from config import config
            if getattr(config, 'ENABLE_SPACE_WEATHER_CACHE', False):
                _persist_space_weather(df, feature_names)
        except Exception as cache_exc:  # 不影响主流程
            logger.warning("Space weather cache persist failed: %s", cache_exc)
        # 若存在缓存部分命中，进行拼接（按原时间顺序）
        if cache_features is not None:
            # 重新构造按 datetimes 顺序的数组：缓存命中的用缓存，缺失的用新抓取最近邻
            combined = []
            cache_i = 0
            new_idx = df.index
            import numpy as _np
            for dt in datetimes:
                if cached_df is not None:
                    diffs = _np.abs((cached_df['timestamp'] - dt).values.astype('timedelta64[m]') / _np.timedelta64(1, 'm'))
                    if diffs.min() <= tol_minutes:
                        # 已命中缓存的条目按先前顺序使用
                        combined.append(cache_features[cache_i])
                        cache_i += 1
                        continue
                # 未命中缓存：用新抓取的最近邻
                diffs_new = _np.abs((new_idx - dt).values.astype('timedelta64[m]') / _np.timedelta64(1, 'm'))
                nearest_new = diffs_new.argmin()
                combined.append(features[nearest_new])
            features = _np.vstack(combined)
        return features.astype(np.float32, copy=False)
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Failed to fetch geomagnetic indices: %s", exc)
        return np.zeros((len(datetimes), num_features), dtype=np.float32)


def broadcast_weather_features(weather_slice: np.ndarray, num_nodes: int) -> np.ndarray:
    """
    Expand [T, F] weather features across the node axis -> [T, N, F].
    """
    if weather_slice.ndim != 2:
        raise ValueError(f"Expected weather slice shape [T, F], got {weather_slice.shape}")
    t, f = weather_slice.shape
    expanded = np.broadcast_to(weather_slice[:, None, :], (t, num_nodes, f))
    return expanded.copy()


def _persist_space_weather(df, feature_names: Sequence[str]) -> None:
    """将空间天气索引保存/追加到本地CSV，按 timestamp 去重。

    文件结构：timestamp,f107,Ap
    若文件已存在：读取→合并→按 timestamp 去重→重新写回。
    """
    from config import config  # 运行时导入，避免循环引用
    path = getattr(config, 'SPACE_WEATHER_CACHE_FILE', 'data/space_weather_indices.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not isinstance(df.index, pd.DatetimeIndex):
        # 尝试将索引转换为 datetime
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            logger.warning("Space weather DataFrame index 非 Datetime，可用性受限，跳过缓存。")
            return

    out_df = df.copy()
    out_df['timestamp'] = out_df.index.to_pydatetime()
    # 只保留目标列（存在的）
    cols = [c for c in feature_names if c in out_df.columns]
    ordered_cols = ['timestamp'] + cols
    out_df = out_df[ordered_cols]

    if os.path.exists(path):
        try:
            old = pd.read_csv(path, parse_dates=['timestamp'])
            merged = pd.concat([old, out_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            merged.to_csv(path, index=False)
            logger.info("✓ 空间天气索引缓存已更新: %s (总记录=%d)", path, len(merged))
            return
        except Exception as e:
            logger.warning("读取现有空间天气缓存失败，尝试重写: %s", e)

    # 初次写入或失败回退
    out_df.sort_values('timestamp').to_csv(path, index=False)
    logger.info("✓ 空间天气索引缓存已创建: %s (记录=%d)", path, len(out_df))


def _load_space_weather_cache() -> pd.DataFrame | None:
    """加载已有缓存文件并返回 DataFrame；失败返回 None。"""
    from config import config
    path = getattr(config, 'SPACE_WEATHER_CACHE_FILE', 'data/space_weather_indices.csv')
    if not os.path.exists(path):
        return None
    try:
        frame = pd.read_csv(path)
        if 'timestamp' not in frame.columns:
            raise ValueError("cache is missing timestamp column")
        timestamps = pd.to_datetime(frame['timestamp'], errors='coerce', utc=True)
        if timestamps.isna().any():
            bad_count = int(timestamps.isna().sum())
            raise ValueError(f"cache contains {bad_count} invalid timestamp(s)")
        frame = frame.copy()
        frame['timestamp'] = timestamps.dt.tz_convert(None)
        for column in SPACE_WEATHER_COLUMNS:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors='coerce')
        frame = frame.drop_duplicates(subset=['timestamp'], keep='last')
        return frame.sort_values('timestamp').reset_index(drop=True)
    except Exception as exc:
        logger.warning("读取空间天气缓存失败: %s", exc)
        return None


@lru_cache(maxsize=8)
def _fetch_geomag_block(datetimes: tuple) -> pd.DataFrame:
    """对一组时间戳调用 geomagindices.get_indices 并返回 DataFrame（缓存结果）。

    使用 lru_cache 避免相同时间集合重复下载同一年份文件。
    注意：datetimes 必须是 tuple 类型以支持哈希缓存。
    """
    from config import config
    # geomagindices 要求 time 可以是列表/数组；我们传入 tuple 以便缓存 key 哈希
    # smooth 参数根据我们之前兼容逻辑尝试设置 False
    if geomagindices is None:
        raise RuntimeError("geomagindices 未安装")
    try:
        return geomagindices.get_indices(list(datetimes), smoothdays=None)
    except TypeError:
        # 回退不带 smooth 参数的旧版本调用
        return geomagindices.get_indices(list(datetimes))
