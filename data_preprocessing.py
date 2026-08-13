"""
数据预处理模块
包含数据预处理器类

重构后的数据流 (USE_HPOP_LABELS=True):
  TLE → SGP4初始化(epoch) → ┬─ SGP4传播 → sgp4_positions/velocities
                           └─ 数值传播 → hpop_positions/velocities (合成标签)
                                       ↓
                           positions = hpop_positions (训练目标)
                           残差 = hpop - sgp4 (STGNN学习目标)
"""

import numpy as np
import pandas as pd
import hashlib
import os
from sklearn.cluster import KMeans
from skyfield.api import load, EarthSatellite
from typing import Dict, List, Optional
from multiprocessing import Pool
from datetime import datetime, timezone
from config import logger, config

# HPOP传播器导入
try:
    from hpop_propagator import HPOPPropagator, PropagationConfig
    _HPOP_AVAILABLE = True
except ImportError:
    _HPOP_AVAILABLE = False
    logger.warning("hpop_propagator 模块未找到，HPOP功能不可用")


def parse_propagation_start_utc(value) -> datetime:
    """Parse an explicit timezone-aware ISO-8601 propagation start."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(('Z', 'z')):
            raw = f"{raw[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(
                f"PROPAGATION_START_UTC must be ISO-8601 with a UTC offset: {value!r}"
            ) from exc
    else:
        raise ValueError("PROPAGATION_START_UTC must be a non-empty ISO-8601 value")
    if parsed.tzinfo is None:
        raise ValueError("PROPAGATION_START_UTC must include an explicit UTC offset")
    return parsed.astimezone(timezone.utc)

def _process_single_satellite_wrapper(sat_id: str, tle_lines: List[str], time_points_dt: List[datetime]) -> Optional[Dict]:
    """
    顶级封装函数，用于并行处理
    """
    # 在Worker进程中重新加载Skyfield对象，避免跨进程传递复杂对象
    from skyfield.api import load
    ts = load.timescale()
    time_steps = ts.from_datetimes(time_points_dt)
    return DataPreprocessor._process_single_satellite(sat_id, tle_lines, time_steps, ts)


def _process_satellite_with_hpop(sat_id: str, tle_lines: List[str], time_points_dt: List[datetime]) -> Optional[Dict]:
    """
    使用HPOP并行处理单颗卫星
    
    Args:
        sat_id: 卫星ID
        tle_lines: TLE两行数据
        time_points_dt: datetime格式的时间点列表
    """
    # 在Worker进程中重新加载Skyfield对象，避免跨进程传递复杂对象
    from skyfield.api import load
    ts = load.timescale()
    time_steps = ts.from_datetimes(time_points_dt)
    return DataPreprocessor._process_single_satellite_hpop(sat_id, tle_lines, time_points_dt, time_steps, ts)


def _resolve_hpop_worker_count(backend_name: str) -> int:
    """Choose a worker count without losing runtime backend configuration.

    Windows spawn workers import a fresh global ``config`` object.  Until the
    complete GMAT settings are serialized into each task, GMAT label generation
    must remain in the configured parent process.
    """

    requested = max(1, int(getattr(config, 'HPOP_PARALLEL_WORKERS', 4)))
    if os.name == 'nt':
        if requested > 1:
            logger.warning(
                "Numerical label generation is forced to one in-process worker on "
                "Windows so spawn cannot lose runtime propagation configuration."
            )
        return 1
    if str(backend_name).lower().startswith('gmat'):
        requested_gmat = max(1, int(getattr(config, 'GMAT_MAX_WORKERS', 1)))
        if requested > 1 or requested_gmat > 1:
            logger.warning(
                "GMAT label generation is forced to one in-process worker so "
                "Windows spawn cannot lose the selected backend and experiment gates."
            )
        return 1
    return requested


class DataPreprocessor:
    """数据预处理器"""
    # SGP4缓存：避免重复对同一卫星在相同时间序列上调用传播器
    # 键： (sat_id, len(time_steps)) -> dict{'positions','velocities'}
    # Keyed by satellite id, exact TLE lines, and a digest of the TT time grid.
    _sgp4_cache: dict = {}
    # HPOP传播器单例
    _hpop_propagator: Optional['HPOPPropagator'] = None
    _hpop_propagator_key: Optional[str] = None

    @staticmethod
    def assign_orbit_plane_ids(satellites_df: pd.DataFrame) -> pd.Series:
        """Assign RAAN-aware orbit-plane labels without singleton planes."""
        if satellites_df.empty:
            return pd.Series(dtype=np.int64, index=satellites_df.index)

        labels = np.zeros(len(satellites_df), dtype=np.int64)
        required_columns = {'raan', 'inclination'}
        if len(satellites_df) <= 1 or not required_columns.issubset(satellites_df.columns):
            return pd.Series(labels, index=satellites_df.index)

        raan = pd.to_numeric(satellites_df['raan'], errors='coerce').to_numpy(dtype=float)
        inclination = pd.to_numeric(
            satellites_df['inclination'], errors='coerce'
        ).to_numpy(dtype=float)
        valid = np.isfinite(raan) & np.isfinite(inclination)
        valid_count = int(valid.sum())
        if valid_count <= 1:
            return pd.Series(labels, index=satellites_df.index)

        min_members = max(2, int(getattr(config, 'PLANE_MIN_SATELLITES', 2)))
        max_clusters = max(1, int(getattr(config, 'MAX_ORBIT_PLANES', 72)))
        configured_clusters = getattr(config, 'ORBIT_PLANE_CLUSTERS', None)
        if configured_clusters is None:
            # Resolve enough planes for larger constellations while keeping at
            # least two satellites per candidate plane for small inputs.
            estimated_clusters = max(
                int(np.ceil(np.sqrt(valid_count))),
                int(np.ceil(valid_count / 20.0)),
            )
        else:
            estimated_clusters = max(1, int(configured_clusters))

        n_clusters = min(
            max_clusters,
            estimated_clusters,
            max(1, valid_count // min_members),
        )
        if n_clusters <= 1:
            return pd.Series(labels, index=satellites_df.index)

        # Unit-circle features make RAAN=359° adjacent to RAAN=1°.
        raan_radians = np.deg2rad(np.mod(raan[valid], 360.0))
        features = np.column_stack([
            np.cos(raan_radians),
            np.sin(raan_radians),
            inclination[valid] / 180.0,
        ])
        valid_labels = KMeans(
            n_clusters=n_clusters,
            n_init=10,
            random_state=int(getattr(config, 'RANDOM_SEED', 42)),
        ).fit_predict(features)

        # KMeans cannot enforce cluster cardinality.  Merge any singleton
        # into its closest non-singleton neighbour instead of recreating the
        # one-satellite-per-plane problem.
        while True:
            cluster_ids, counts = np.unique(valid_labels, return_counts=True)
            singleton_ids = cluster_ids[counts < min_members]
            non_singleton_ids = cluster_ids[counts >= min_members]
            if len(singleton_ids) == 0 or len(cluster_ids) <= 1 or len(non_singleton_ids) == 0:
                break
            for cluster_id in singleton_ids:
                member_indices = np.flatnonzero(valid_labels == cluster_id)
                candidate_indices = [
                    np.flatnonzero(valid_labels == candidate_id)
                    for candidate_id in non_singleton_ids
                ]
                centres = np.vstack([
                    features[indices].mean(axis=0) for indices in candidate_indices
                ])
                for member_idx in member_indices:
                    nearest = int(np.argmin(np.sum((centres - features[member_idx]) ** 2, axis=1)))
                    valid_labels[member_idx] = non_singleton_ids[nearest]

        _, valid_labels = np.unique(valid_labels, return_inverse=True)
        labels[valid] = valid_labels
        return pd.Series(labels, index=satellites_df.index)
    
    @classmethod
    def get_hpop_propagator(cls) -> 'HPOPPropagator':
        """获取或创建HPOP传播器单例"""
        config_names = (
            'HPOP_BACKEND', 'HPOP_INCLUDE_J2', 'HPOP_INCLUDE_DRAG',
            'HPOP_INCLUDE_SRP', 'HPOP_INCLUDE_THIRD_BODY', 'HPOP_ATMOSPHERE_MODEL',
            'HPOP_SPACECRAFT_MASS_KG', 'HPOP_CROSS_SECTION_M2', 'HPOP_CD',
            'HPOP_INTEGRATOR', 'HPOP_RTOL', 'HPOP_ATOL', 'GMAT_ROOT',
            'GMAT_EXECUTABLE', 'GMAT_TIMEOUT_SECONDS', 'GMAT_GRAVITY_DEGREE',
            'GMAT_GRAVITY_ORDER', 'GMAT_GRAVITY_FILE', 'GMAT_ATMOSPHERE_MODEL',
            'GMAT_SPACE_WEATHER_MODE', 'GMAT_ALLOW_TLE_SEEDED_EXPERIMENT',
            'GMAT_REQUIRE_EOP_COVERAGE', 'GMAT_ALLOW_PREDICTED_SPACE_WEATHER',
            'GMAT_CSSI_SPACE_WEATHER_FILE', 'GMAT_SCHATTEN_FILE', 'GMAT_F107',
            'GMAT_F107A', 'GMAT_MAGNETIC_INDEX', 'GMAT_INTEGRATOR',
            'GMAT_INITIAL_STEP_SECONDS', 'GMAT_MINIMUM_STEP_SECONDS',
            'GMAT_MAXIMUM_STEP_SECONDS', 'GMAT_ACCURACY', 'GMAT_MAX_STEP_ATTEMPTS',
            'GMAT_RELATIVISTIC_CORRECTION', 'GMAT_SGP4_POSITION_TOLERANCE_KM',
            'GMAT_SGP4_VELOCITY_TOLERANCE_KM_S', 'GMAT_KEEP_TEMPORARY_FILES',
        )
        values = tuple((name, repr(getattr(config, name, None))) for name in config_names)
        config_key = hashlib.sha256(repr(values).encode('utf-8')).hexdigest()
        if (
            cls._hpop_propagator is None
            or cls._hpop_propagator_key != config_key
        ) and _HPOP_AVAILABLE:
            prop_config = PropagationConfig(
                include_j2=config.HPOP_INCLUDE_J2,
                include_drag=config.HPOP_INCLUDE_DRAG,
                include_srp=getattr(config, 'HPOP_INCLUDE_SRP', False),
                include_third_body=getattr(config, 'HPOP_INCLUDE_THIRD_BODY', False),
                atmosphere_model=getattr(config, 'HPOP_ATMOSPHERE_MODEL', 'exponential'),
                mass_kg=getattr(config, 'HPOP_SPACECRAFT_MASS_KG', 260.0),
                cross_section_m2=getattr(config, 'HPOP_CROSS_SECTION_M2', 10.0),
                cd=getattr(config, 'HPOP_CD', 2.2),
                integrator=getattr(config, 'HPOP_INTEGRATOR', 'DOP853'),
                rtol=getattr(config, 'HPOP_RTOL', 1e-10),
                atol=getattr(config, 'HPOP_ATOL', 1e-12),
            )
            cls._hpop_propagator = HPOPPropagator(
                backend=getattr(config, 'HPOP_BACKEND', 'auto'),
                prop_config=prop_config
            )
            cls._hpop_propagator_key = config_key
        return cls._hpop_propagator
    
    @staticmethod
    def tle_to_eci_sequence(tle_data: Dict[str, List[str]], time_steps=None) -> pd.DataFrame:
        """
        将TLE数据转换为ECI坐标序列
        
        根据 config.USE_HPOP_LABELS 决定数据流:
        - True:  使用HPOP作为训练标签 (positions=hpop, sgp4_positions=sgp4基线)
        - False: 使用SGP4绝对状态作为标签（不生成合成残差）
        """
        if not tle_data:
            logger.error("没有有效的TLE数据需要处理")
            return pd.DataFrame()
        
        hpop_requested = bool(getattr(config, 'USE_HPOP_LABELS', False))
        if hpop_requested and not _HPOP_AVAILABLE:
            raise RuntimeError(
                "HPOP labels were requested, but no HPOP propagator is available. "
                "Use --no-hpop (absolute SGP4 mode) or install/configure an HPOP backend."
            )

        ts = load.timescale()
        use_hpop = hpop_requested
        
        # 修正时间步生成逻辑，使其更清晰
        if time_steps is None:
            configured_start = getattr(config, 'PROPAGATION_START_UTC', None)
            if configured_start is None:
                start_time = ts.now()
            else:
                start_datetime = parse_propagation_start_utc(configured_start)
                start_time = ts.from_datetime(start_datetime)
                logger.info(
                    "Using fixed propagation start UTC: %s",
                    start_datetime.isoformat(),
                )
            # 使用更明确的单位转换，Skyfield的时间单位是天
            time_step_days = config.TIME_STEP_HOURS / 24.0
            time_steps = [
                start_time + i * time_step_days
                for i in range(int(config.TOTAL_HOURS / config.TIME_STEP_HOURS))
            ]
        
        # 转换时间步为datetime格式 (HPOP需要)
        time_points_dt = []
        for t in time_steps:
            if hasattr(t, 'utc_datetime'):
                try:
                    value = t.utc_datetime()
                except Exception as exc:
                    raise ValueError(f"Unable to convert propagation timestamp {t!r} to UTC") from exc
            elif isinstance(t, datetime):
                value = t
            else:
                raise TypeError(
                    "Propagation timestamps must be Skyfield Time or datetime objects; "
                    f"got {type(t).__name__}"
                )
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            else:
                value = value.astimezone(timezone.utc)
            time_points_dt.append(value)
        
        if use_hpop:
            logger.info("使用数值传播后端生成带来源标记的合成训练标签")
            preflight = DataPreprocessor.get_hpop_propagator()
            preflight.validate_tle_label_generation(time_points_dt)
            # HPOP 模式：使用所选数值传播后端生成合成标签
            # 使用多进程并行处理
            tasks = [(sat_id, tle_lines, time_points_dt) for sat_id, tle_lines in tle_data.items()]
            num_workers = _resolve_hpop_worker_count(preflight.backend_name)
            logger.info(f"启动 {num_workers} 个并行Worker进行HPOP传播...")

            use_process_pool = bool(getattr(config, 'HPOP_USE_PROCESS_POOL', True))
            if use_process_pool and num_workers > 1:
                with Pool(processes=num_workers) as pool:
                    results = [
                        r for r in pool.starmap(_process_satellite_with_hpop, tasks)
                        if r is not None
                    ]
            else:
                results = []
                for task in tasks:
                    result = _process_satellite_with_hpop(*task)
                    if result is not None:
                        results.append(result)
        else:
            # This is explicit SGP4 absolute-mode data.  It must never be
            # turned into synthetic residual labels when HPOP is unavailable.
            # Explicit absolute mode: SGP4 states with no synthetic residual.
            tasks = [(sat_id, tle_lines, time_points_dt) for sat_id, tle_lines in tle_data.items()]
            configured_workers = max(
                1, int(getattr(config, 'SGP4_PARALLEL_WORKERS', 1) or 1)
            )
            num_workers = min(configured_workers, len(tasks))
            if num_workers > 1:
                with Pool(processes=num_workers) as pool:
                    results = [
                        result
                        for result in pool.starmap(_process_single_satellite_wrapper, tasks)
                        if result is not None
                    ]
            else:
                results = []
                for task in tasks:
                    result = _process_single_satellite_wrapper(*task)
                    if result is not None:
                        results.append(result)
        
        satellites = {res['sat_id']: res for res in results if res is not None}
        
        if not satellites:
            if use_hpop:
                raise RuntimeError(
                    "HPOP label generation produced no valid satellites; refusing to train on synthetic residual labels."
                )
            logger.error("没有有效的TLE数据可以处理")
            return pd.DataFrame()
        
        df = pd.DataFrame.from_dict(satellites, orient='index')

        # Benchmark subsets encode their source constellation in each TLE name
        # as ``group::satellite``. Preserve that identity as data rather than
        # relying on a later filename or row-order convention.
        satellite_ids = [str(value) for value in df.index]
        if any('::' in satellite_id for satellite_id in satellite_ids):
            constellation_ids = []
            for satellite_id in satellite_ids:
                prefix, separator, _ = satellite_id.partition('::')
                if not separator or not prefix.strip():
                    raise ValueError(
                        "All satellite IDs must use a non-empty 'constellation::name' "
                        "prefix when constellation identity is present"
                    )
                constellation_ids.append(prefix.strip())
            df['constellation_id'] = constellation_ids

        # 数据清洗与派生特征
        if getattr(config, 'ENABLE_DATA_CLEANING', True):
            try:
                df = DataPreprocessor.clean_and_enrich(df)
            except Exception as e:
                logger.warning(f"数据清洗阶段发生异常，保留原始数据: {e}")
        
        # RAAN-aware clustering keeps 359° and 1° adjacent and avoids
        # assigning every satellite its own plane in small constellations.
        df['plane_id'] = DataPreprocessor.assign_orbit_plane_ids(df)

        # 多壳层识别：基于半长轴/倾角/偏心率
        if getattr(config, 'ENABLE_SHELL_IDENTIFICATION', False):
            try:
                df['shell_id'] = DataPreprocessor.identify_orbit_shells(df)
                shell_counts = df['shell_id'].value_counts().to_dict()
                logger.info(f"壳层分布统计: {shell_counts}")
            except Exception as e:
                logger.warning(f"壳层识别失败，回退默认单壳层: {e}")
                df['shell_id'] = 0
        else:
            df['shell_id'] = 0
        
        if 'label_source' not in df.columns:
            df['label_source'] = 'hpop' if use_hpop else 'sgp4_absolute'
        label_sources = sorted(
            {
                str(value).strip().lower()
                for value in df['label_source']
                if str(value).strip()
            }
        )
        label_source = label_sources[0] if len(label_sources) == 1 else 'mixed'
        df.attrs['label_source'] = label_source
        if 'force_model_fingerprint' in df.columns:
            fingerprints = sorted(
                {
                    str(value).strip()
                    for value in df['force_model_fingerprint']
                    if str(value).strip()
                }
            )
            df.attrs['force_model_fingerprint'] = (
                fingerprints[0] if len(fingerprints) == 1 else 'mixed'
            )
        logger.info(f"成功处理{len(df)}颗卫星的数据 (label_source={label_source})")
        return df
    
    @staticmethod
    def _process_single_satellite(sat_id: str, tle_lines: List[str], time_steps: List, ts) -> Optional[Dict]:
        """
        处理单个卫星的显式 SGP4 绝对模式数据。

        Residual labels are produced only by _process_single_satellite_hpop.
        """
        try:
            sat = EarthSatellite(tle_lines[0], tle_lines[1], sat_id, ts)
            if hasattr(time_steps, 'tt'):
                time_values = np.asarray(time_steps.tt, dtype='<f8')
            else:
                time_values = np.asarray([float(t.tt) for t in time_steps], dtype='<f8')
            time_fingerprint = hashlib.blake2b(
                time_values.tobytes(), digest_size=16
            ).digest()
            cache_key = (sat_id, tle_lines[0], tle_lines[1], time_fingerprint)
            if cache_key in DataPreprocessor._sgp4_cache:
                cached = DataPreprocessor._sgp4_cache[cache_key]
                sgp4_positions = cached['positions']
                sgp4_velocities = cached['velocities']
            else:
                sgp4_positions_list, sgp4_velocities_list = [], []
                for t in time_steps:
                    geocentric = sat.at(t)
                    sgp4_positions_list.append(geocentric.position.km)
                    sgp4_velocities_list.append(geocentric.velocity.km_per_s)
                sgp4_positions = np.array(sgp4_positions_list, dtype=np.float64)
                sgp4_velocities = np.array(sgp4_velocities_list, dtype=np.float64)
                DataPreprocessor._sgp4_cache[cache_key] = {
                    'positions': sgp4_positions,
                    'velocities': sgp4_velocities
                }

            if not (np.all(np.isfinite(sgp4_positions)) and np.all(np.isfinite(sgp4_velocities))):
                logger.warning(f"卫星{sat_id}的SGP4数据包含非有限值")
                return None
            
            # 🔍 关键修复：检查是否有大量零值数据（表示计算失败）
            zero_timesteps = np.where(np.all(np.isclose(sgp4_positions, 0.0, atol=1e-10), axis=1))[0]
            if len(zero_timesteps) > 0:
                logger.warning(
                    f"卫星{sat_id}在{len(zero_timesteps)}/{len(sgp4_positions)}个时间步返回全零位置: "
                    f"时间步{zero_timesteps[:5]}{'...' if len(zero_timesteps) > 5 else ''}"
                )
                # 如果超过50%的时间步是零，跳过这个卫星
                if len(zero_timesteps) / len(sgp4_positions) > 0.5:
                    logger.warning(f"卫星{sat_id}零值数据过多(>{50}%)，跳过")
                    return None

            # SGP4-only data remains an absolute target with explicit provenance.
            result = {
                'sat_id': sat_id,
                'timestamps': [t.utc_iso(places=6) for t in time_steps],
                'inclination': sat.model.inclo * 180 / np.pi,
                'raan': sat.model.nodeo * 180 / np.pi,
                'eccentricity': sat.model.ecco,
                'semi_major_axis_km': sat.model.a * 6378.137,
                'positions': sgp4_positions,
                'velocities': sgp4_velocities,
                # Inference may load a residual checkpoint.  Keep the SGP4
                # baseline explicitly while retaining absolute SGP4 states as
                # the only observations available at prediction time.
                'sgp4_positions': sgp4_positions.copy(),
                'sgp4_velocities': sgp4_velocities.copy(),
                'label_source': 'sgp4_absolute',
                **DataPreprocessor._tle_forecast_metadata(sat, time_steps),
            }

            return result

        except Exception as e:
            logger.warning(f"处理卫星{sat_id}的TLE数据失败: {e}")
            return None

    @staticmethod
    def _process_single_satellite_hpop(
        sat_id: str, 
        tle_lines: List[str], 
        time_points_dt: List[datetime],
        time_steps: List,  # Skyfield时间对象
        ts
    ) -> Optional[Dict]:
        """
        使用所选数值传播后端处理单颗卫星
        
        数据流:
        TLE → SGP4(epoch) → ┬─ SGP4传播 → sgp4_positions (基线)
                           └─ 数值传播 → hpop_positions (合成标签)
                                       ↓
                           positions = hpop_positions (训练目标)
        
        STGNN将学习: hpop_positions - sgp4_positions (残差)
        推理时: 预测 = SGP4 + STGNN修正 ≈ HPOP精度
        """
        try:
            # Satellite metadata still comes from Skyfield, while the selected
            # propagator owns the target/baseline contract and frame checks.
            sat = EarthSatellite(tle_lines[0], tle_lines[1], sat_id, ts)
            propagator = DataPreprocessor.get_hpop_propagator()
            if propagator is None:
                logger.warning(
                    "Skipping satellite %s: HPOP label generation was requested but no propagator is available.",
                    sat_id,
                )
                return None
            
            try:
                residual = propagator.compute_sgp4_hpop_residual(
                    tle_lines[0], tle_lines[1], sat_id, time_points_dt
                )
                sgp4_positions = np.asarray(
                    residual['sgp4_positions'], dtype=np.float64
                )
                sgp4_velocities = np.asarray(
                    residual['sgp4_velocities'], dtype=np.float64
                )
                hpop_positions = np.asarray(
                    residual['hpop_positions'], dtype=np.float64
                )
                hpop_velocities = np.asarray(
                    residual['hpop_velocities'], dtype=np.float64
                )
            except Exception as e:
                logger.warning("Skipping satellite %s after HPOP propagation failure: %s", sat_id, e)
                return None
            
            expected_shape = (len(time_points_dt), 3)
            state_arrays = {
                'sgp4_positions': sgp4_positions,
                'sgp4_velocities': sgp4_velocities,
                'hpop_positions': hpop_positions,
                'hpop_velocities': hpop_velocities,
            }
            invalid_shapes = {
                name: value.shape
                for name, value in state_arrays.items()
                if value.shape != expected_shape
            }
            if invalid_shapes:
                logger.warning(
                    "Skipping satellite %s: propagator arrays violate shape %s: %s",
                    sat_id,
                    expected_shape,
                    invalid_shapes,
                )
                return None
            if not all(np.isfinite(value).all() for value in state_arrays.values()):
                logger.warning(
                    "Skipping satellite %s: propagator target/baseline contains non-finite values",
                    sat_id,
                )
                return None
            
            # 3. 计算残差统计 (用于日志和验证)
            pos_residual = hpop_positions - sgp4_positions
            vel_residual = hpop_velocities - sgp4_velocities
            pos_residual_rms = np.sqrt(np.mean(np.sum(pos_residual**2, axis=-1)))
            vel_residual_rms = np.sqrt(np.mean(np.sum(vel_residual**2, axis=-1)))
            
            # 4. 构建返回字典
            provenance = propagator.get_provenance()
            label_source = str(provenance.get('label_source', 'hpop')).strip().lower()
            result = {
                'sat_id': sat_id,
                'timestamps': [t.utc_iso(places=6) for t in time_steps],
                'inclination': sat.model.inclo * 180 / np.pi,
                'raan': sat.model.nodeo * 180 / np.pi,
                'eccentricity': sat.model.ecco,
                'semi_major_axis_km': sat.model.a * 6378.137,
                'label_source': label_source,
                'label_quality': provenance.get('label_quality', 'synthetic_tle_seeded'),
                'propagator_backend': provenance.get('backend', propagator.backend_name),
                'propagator_backend_version': provenance.get('backend_version'),
                'state_frame': provenance.get('state_frame', 'GCRS'),
                'native_state_frame': provenance.get('native_state_frame', 'GCRS'),
                'native_residual_frame': provenance.get('native_residual_frame'),
                'baseline_frame': provenance.get('baseline_frame', 'GCRS'),
                'frame_transform': provenance.get('frame_transform'),
                'time_scale': provenance.get('time_scale', 'UTC'),
                'state_units': provenance.get('state_units', 'km,km/s'),
                'force_model_fingerprint': provenance.get('force_model_fingerprint'),
                'sgp4_alignment_max_position_km': provenance.get(
                    'sgp4_alignment_max_position_km'
                ),
                'sgp4_alignment_max_velocity_km_s': provenance.get(
                    'sgp4_alignment_max_velocity_km_s'
                ),
                'alignment_check_is_orbit_truth_validation': provenance.get(
                    'alignment_check_is_orbit_truth_validation'
                ),
                'propagator_provenance': provenance,
                # positions 使用带 label_source 的数值传播结果作为训练目标
                'positions': hpop_positions,
                'velocities': hpop_velocities,
                # SGP4基线用于残差计算
                'sgp4_positions': sgp4_positions,
                'sgp4_velocities': sgp4_velocities,
                # 可选：保留原始HPOP结果便于调试
                'hpop_positions': hpop_positions,
                'hpop_velocities': hpop_velocities,
                'numerical_positions': hpop_positions,
                'numerical_velocities': hpop_velocities,
                # 残差统计
                'pos_residual_rms_km': pos_residual_rms,
                'vel_residual_rms_km_s': vel_residual_rms,
                **DataPreprocessor._tle_forecast_metadata(sat, time_steps),
            }
            
            return result
            
        except Exception as e:
            logger.warning(f"HPOP处理卫星{sat_id}失败: {e}")
            return None

    @staticmethod
    def _tle_forecast_metadata(sat, time_steps) -> Dict:
        """Capture forecast-origin metadata available from the input TLE."""
        tle_epoch = sat.epoch.utc_datetime()
        if tle_epoch.tzinfo is None:
            tle_epoch = tle_epoch.replace(tzinfo=timezone.utc)
        else:
            tle_epoch = tle_epoch.astimezone(timezone.utc)
        first_time = time_steps[0]
        sequence_start = (
            first_time.utc_datetime()
            if hasattr(first_time, 'utc_datetime')
            else first_time
        )
        if sequence_start.tzinfo is None:
            sequence_start = sequence_start.replace(tzinfo=timezone.utc)
        else:
            sequence_start = sequence_start.astimezone(timezone.utc)
        mean_motion_rev_per_day = float(sat.model.no_kozai) * 1440.0 / (2.0 * np.pi)
        return {
            'tle_epoch_utc': tle_epoch.isoformat(),
            'sequence_start_utc': sequence_start.isoformat(),
            'tle_age_hours_at_sequence_start': (
                sequence_start - tle_epoch
            ).total_seconds() / 3600.0,
            'tle_bstar': float(sat.model.bstar),
            'tle_mean_motion_rev_per_day': mean_motion_rev_per_day,
            'forecast_origin_definition': 'last_input_timestamp_utc',
        }

    @staticmethod
    def identify_orbit_shells(satellites_df: pd.DataFrame) -> pd.Series:
        """识别壳层: 使用半长轴(近似高度)、倾角、偏心率聚类

        优先使用 KMeans（稳定），可选 DBSCAN（自动簇数）
        返回: shell_id Series
        """
        import numpy as np
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans, DBSCAN

        if satellites_df.empty:
            return pd.Series([0]*0)

        features = np.column_stack([
            satellites_df['semi_major_axis_km'].values,
            satellites_df['inclination'].values,
            satellites_df['eccentricity'].values
        ])
        scaler = StandardScaler()
        feat_scaled = scaler.fit_transform(features)

        method = getattr(config, 'SHELL_CLUSTERING_METHOD', 'kmeans')
        shell_labels = None

        if method == 'dbscan':
            eps = float(getattr(config, 'SHELL_DBSCAN_EPS', 0.05))
            min_samples = int(getattr(config, 'SHELL_DBSCAN_MIN_SAMPLES', 10))
            clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(feat_scaled)
            shell_labels = clustering.labels_
            # 噪声点(-1)归入众数簇
            if np.any(shell_labels == -1):
                mode_label = int(pd.Series(shell_labels[shell_labels != -1]).mode().iloc[0]) if np.any(shell_labels != -1) else 0
                shell_labels[shell_labels == -1] = mode_label
        else:  # kmeans
            k = getattr(config, 'SHELL_KMEANS_N', None)
            if k is None:
                # 简单估计簇数：高度分布四分位差与倾角多样性结合
                unique_incl = len(pd.qcut(satellites_df['inclination'], q=4, duplicates='drop'))
                k = max(2, min(8, unique_incl + 1))  # 限制在 2..8
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
            shell_labels = kmeans.fit_predict(feat_scaled)

        return pd.Series(shell_labels, index=satellites_df.index)
    
    @staticmethod
    def augment_data(satellites_df: pd.DataFrame, perturbation_magnitude: float = 1.0) -> pd.DataFrame:
        """数据增强 - 通过添加小幅扰动生成额外样本
        
        Args:
            satellites_df: 原始卫星数据
            perturbation_magnitude: 扰动幅度（km），默认1.0km
            
        Returns:
            增强后的数据（原始数据 + 扰动数据）
        """
        import numpy as np
        import pandas as pd
        from config import logger
        
        if satellites_df.empty:
            logger.warning("输入数据为空，跳过数据增强")
            return satellites_df
        
        augmented_rows = []
        
        for idx, row in satellites_df.iterrows():
            # 保留原始数据
            augmented_rows.append(row.copy())
            
            try:
                # 获取位置和速度数据
                positions = np.asarray(row['positions']).copy()
                velocities = np.asarray(row['velocities']).copy()

                # 添加随机扰动（高斯噪声）
                pos_noise = np.random.normal(0, perturbation_magnitude, positions.shape)
                vel_noise = np.random.normal(0, perturbation_magnitude * 0.001, velocities.shape)  # 速度扰动更小

                perturbed_positions = positions + pos_noise
                perturbed_velocities = velocities + vel_noise

                # 创建增强样本（噪声扰动）
                aug_row = row.copy()
                aug_row['positions'] = perturbed_positions
                aug_row['velocities'] = perturbed_velocities
                aug_row['sat_id'] = f"{row['sat_id']}_aug"
                augmented_rows.append(aug_row)

                # 新增增强1：时间偏移（循环滚动）
                if np.random.rand() < 0.5 and positions.shape[0] >= 2:
                    shift = int(np.random.randint(-3, 4))
                    if shift != 0:
                        aug_row2 = row.copy()
                        aug_row2['positions'] = np.roll(positions, shift, axis=0)
                        aug_row2['velocities'] = np.roll(velocities, shift, axis=0)
                        aug_row2['sat_id'] = f"{row['sat_id']}_shift{shift:+d}"
                        augmented_rows.append(aug_row2)

                # 新增增强2：轨道面编号轻微扰动（若存在 plane_id）
                if 'plane_id' in row and pd.notna(row['plane_id']) and np.random.rand() < 0.3:
                    try:
                        plane = int(row['plane_id'])
                        perturbed = plane + int(np.random.randint(-3, 4))
                        # 合理裁剪（Starlink常见 0..71）
                        perturbed = max(0, min(71, perturbed))
                        aug_row3 = row.copy()
                        aug_row3['plane_id'] = perturbed
                        aug_row3['sat_id'] = f"{row['sat_id']}_plane{perturbed}"
                        augmented_rows.append(aug_row3)
                    except Exception:
                        pass

            except Exception as e:
                logger.warning(f"卫星 {row.get('sat_id', idx)} 数据增强失败: {e}")
                continue
        
        if not augmented_rows:
            logger.warning("数据增强未生成任何样本")
            return satellites_df
        
        augmented_df = pd.DataFrame(augmented_rows)
        logger.info(f"数据增强完成: {len(satellites_df)} → {len(augmented_df)} 条记录")
        
        return augmented_df

    @staticmethod
    def clean_and_enrich(df: pd.DataFrame) -> pd.DataFrame:
        """清洗数据并添加分层所需特征。

        - 速度模长范围过滤（LEO经验6.5–8.5 km/s，可由配置覆盖）
        - 偏心率上限过滤（默认0.2，宽松）
        - 计算每颗卫星的平均轨道高度（基于位置范数均值减地球半径）
        - 生成高度/倾角分箱标签，便于后续分层划分
        """
        import numpy as np
        import pandas as pd

        if df.empty:
            return df

        vel_lo, vel_hi = getattr(config, 'CLEAN_VELOCITY_RANGE_KM_S', (6.5, 8.5))
        ecc_max = getattr(config, 'CLEAN_ECC_MAX', 0.2)
        R_EARTH = 6378.137

        mask_ok = []
        mean_altitudes = []

        for _, row in df.iterrows():
            ok = True
            try:
                positions = np.asarray(row['positions'])
                velocities = np.asarray(row['velocities'])
            except Exception:
                ok = False

            if ok and not (np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))):
                ok = False

            if ok:
                try:
                    mags = np.linalg.norm(velocities, axis=-1)
                    m = float(np.nanmedian(mags))
                    if not (vel_lo <= m <= vel_hi):
                        ok = False
                except Exception:
                    ok = False

            if ok and float(row.get('eccentricity', 0.0)) > ecc_max:
                ok = False

            if ok:
                try:
                    radii = np.linalg.norm(positions, axis=-1)
                    mean_alt = float(np.nanmean(radii) - R_EARTH)
                except Exception:
                    mean_alt = np.nan
                    ok = False
            else:
                mean_alt = np.nan

            mask_ok.append(ok)
            mean_altitudes.append(mean_alt)

        mask_arr = np.asarray(mask_ok, dtype=bool)
        cleaned = df.loc[mask_arr].copy()
        cleaned['mean_altitude_km'] = np.asarray(mean_altitudes, dtype=np.float32)[mask_arr]

        # 分箱：高度（分位）
        try:
            alt_bins = int(getattr(config, 'STRATA_ALT_BINS', 4))
            if alt_bins >= 2 and cleaned['mean_altitude_km'].notna().sum() >= alt_bins:
                cleaned['alt_bin'] = pd.qcut(cleaned['mean_altitude_km'], q=alt_bins, labels=False, duplicates='drop')
            else:
                cleaned['alt_bin'] = 0
        except Exception:
            cleaned['alt_bin'] = 0

        # 分箱：倾角
        try:
            inc_edges = list(getattr(config, 'STRATA_INC_BINS', (0, 30, 60, 90)))
            cleaned['inc_bin'] = pd.cut(cleaned['inclination'], bins=inc_edges, labels=False, include_lowest=True)
            cleaned['inc_bin'] = cleaned['inc_bin'].fillna(0).astype(int)
        except Exception:
            cleaned['inc_bin'] = 0

        return cleaned
