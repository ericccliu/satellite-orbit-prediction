"""
HPOP (High-Precision Orbit Propagator) 集成模块

本模块提供数值轨道传播器接口，用于生成带明确来源的合成训练标签。
这些标签可用于传播器代理实验；其精度与真实性必须由外部星历独立验证。

支持的后端:
1. poliastro (Python, 开源)
2. GMAT (NASA, 需外部安装)
3. Orekit (ESA, 需Java环境)
4. STK (AGI, 商业软件)

数据流:
TLE → SGP4初始化(起点状态) → HPOP传播 → hpop_positions/velocities
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple, Union
import hashlib
import json
import numpy as np
from datetime import datetime, timedelta, timezone
from config import config, logger


HPOP_ADAPTER_VERSION = "2"

# 尝试导入可选依赖
try:
    from poliastro.bodies import Earth
    from poliastro.twobody import Orbit
    from poliastro.twobody.propagation import cowell
    from astropy import units as u
    from astropy.time import Time
    _POLIASTRO_AVAILABLE = True
    _POLIASTRO_VERSION = None
    try:
        import poliastro
        _POLIASTRO_VERSION = poliastro.__version__
    except:
        pass
except ImportError as e:
    _POLIASTRO_AVAILABLE = False
    _POLIASTRO_VERSION = None
    logger.warning(f"poliastro 未安装或导入失败，HPOP功能受限。安装: pip install poliastro. 错误: {e}")

try:
    import orekit
    from org.orekit.propagation.numerical import NumericalPropagator
    _OREKIT_AVAILABLE = True
except ImportError:
    _OREKIT_AVAILABLE = False


@dataclass
class PropagationConfig:
    """轨道传播配置"""
    # 摄动力配置
    include_j2: bool = True           # J2 (地球扁率)
    include_j3: bool = False          # J3
    include_j4: bool = False          # J4
    include_drag: bool = True         # 大气阻力
    include_srp: bool = False         # 太阳辐射压力
    include_third_body: bool = False  # 第三体引力 (日/月)
    
    # 大气模型
    atmosphere_model: str = 'exponential'  # 'exponential', 'nrlmsise00', 'jb2008'
    
    # 航天器参数 (用于阻力/SRP计算)
    mass_kg: float = 260.0            # Starlink v1.5 约260kg
    cross_section_m2: float = 10.0    # 有效横截面积
    cd: float = 2.2                   # 阻力系数
    cr: float = 1.5                   # 辐射压系数
    
    # 数值积分配置
    integrator: str = 'DOP853'        # 'RK45', 'DOP853', 'LSODA'
    rtol: float = 1e-10               # 相对容差
    atol: float = 1e-12               # 绝对容差


class HPOPPropagationError(RuntimeError):
    """Raised when a requested HPOP propagation cannot produce HPOP output."""


# The exponential density model is intentionally simple, but its drag equation
# is evaluated in SI units.  ECI state vectors elsewhere in this module are
# expressed in km and km/s.
_EARTH_ROTATION_RATE_RAD_S = 7.2921150e-5


def _as_utc_datetime(value: datetime, *, name: str) -> datetime:
    """Treat naive datetimes as UTC and convert aware datetimes to UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _normalize_time_points(time_points: List[datetime]) -> List[datetime]:
    return [_as_utc_datetime(time_point, name="time point") for time_point in time_points]


def _validate_initial_state(initial_state: np.ndarray) -> np.ndarray:
    state = np.asarray(initial_state, dtype=float)
    if state.shape != (6,):
        raise ValueError(f"initial_state must have shape (6,), got {state.shape}")
    if not np.isfinite(state).all():
        raise ValueError("initial_state must contain only finite values")
    return state.copy()


def _exponential_drag_acceleration(
    position_km: np.ndarray,
    velocity_km_s: np.ndarray,
    prop_config: PropagationConfig,
    earth_radius_km: float,
) -> np.ndarray:
    """Compute co-rotating-atmosphere drag in km/s² from an ECI state."""
    if prop_config.mass_kg <= 0:
        raise ValueError("mass_kg must be positive when drag is enabled")
    if prop_config.cross_section_m2 < 0:
        raise ValueError("cross_section_m2 must not be negative")
    if prop_config.cd < 0:
        raise ValueError("cd must not be negative")

    position_km = np.asarray(position_km, dtype=float)
    velocity_km_s = np.asarray(velocity_km_s, dtype=float)
    radius_km = np.linalg.norm(position_km)
    if radius_km == 0:
        raise ValueError("cannot compute drag for a zero-radius state")

    altitude_km = radius_km - earth_radius_km
    if not 100.0 < altitude_km < 1000.0:
        return np.zeros(3)

    # Exponential atmosphere referenced at 120 km.
    rho_ref_kg_m3 = 2.5e-11
    reference_altitude_km = 120.0
    scale_height_km = 40.0
    density_kg_m3 = rho_ref_kg_m3 * np.exp(
        -(altitude_km - reference_altitude_km) / scale_height_km
    )

    # The atmosphere is assumed to co-rotate with Earth.  Drag must use the
    # velocity relative to that atmosphere, not the inertial ECI velocity.
    atmosphere_velocity_km_s = np.cross(
        np.array([0.0, 0.0, _EARTH_ROTATION_RATE_RAD_S]), position_km
    )
    relative_velocity_m_s = (velocity_km_s - atmosphere_velocity_km_s) * 1000.0
    relative_speed_m_s = np.linalg.norm(relative_velocity_m_s)
    if relative_speed_m_s == 0.0 or prop_config.cd == 0.0 or prop_config.cross_section_m2 == 0.0:
        return np.zeros(3)

    ballistic_coefficient_m2_kg = (
        prop_config.cd * prop_config.cross_section_m2 / prop_config.mass_kg
    )
    acceleration_m_s2 = (
        -0.5
        * ballistic_coefficient_m2_kg
        * density_kg_m3
        * relative_speed_m_s
        * relative_velocity_m_s
    )
    return acceleration_m_s2 * 1e-3


def estimate_spacecraft_params(sat_name: str) -> Dict[str, float]:
    """
    根据卫星名称智能估算物理参数 (质量, 横截面积)
    
    基于公开的星座参数进行启发式匹配。
    """
    name = sat_name.upper()
    params = {}
    
    # Starlink 星座
    if "STARLINK" in name:
        # 默认为 v1.5 (最常见)
        params = {
            "mass_kg": 260.0,
            "cross_section_m2": 10.0, # 太阳能板展开后估算
            "cd": 2.2,
            "cr": 1.5
        }
        # 细分型号
        if "MINI" in name or "V2" in name: # V2 Mini
            params["mass_kg"] = 800.0
            params["cross_section_m2"] = 30.0 # 估算值
        else:
            try:
                # 尝试解析编号判断是否为早期版本
                # 处理 "STARLINK-11469 [DTC]" 这种情况
                last_part = name.split('-')[-1]
                # 提取数字部分 (取第一个空格前的部分，并过滤非数字字符)
                number_str = ''.join(filter(str.isdigit, last_part.split()[0]))
                if number_str and int(number_str) < 1000:
                    params["mass_kg"] = 227.0
            except Exception:
                pass # 解析失败则保持默认 v1.5 参数
            
    # OneWeb 星座
    elif "ONEWEB" in name:
        params = {
            "mass_kg": 148.0,
            "cross_section_m2": 1.5,
            "cd": 2.2,
            "cr": 1.3
        }
        
    # Iridium NEXT
    elif "IRIDIUM" in name:
        params = {
            "mass_kg": 860.0,
            "cross_section_m2": 4.0,
            "cd": 2.2,
            "cr": 1.4
        }
        
    # 国际空间站
    elif "ISS" in name or "ZARYA" in name:
        params = {
            "mass_kg": 450000.0,
            "cross_section_m2": 1500.0,
            "cd": 2.0,
            "cr": 1.2
        }
        
    # 中国空间站
    elif "CSS" in name or "TIANHE" in name:
        params = {
            "mass_kg": 100000.0,
            "cross_section_m2": 300.0,
            "cd": 2.0,
            "cr": 1.2
        }

    return params


class HPOPBackend(ABC):
    """数值轨道传播器抽象基类。后端精度必须独立验证。"""
    
    @abstractmethod
    def propagate(
        self,
        initial_state: np.ndarray,  # [x,y,z,vx,vy,vz] in km, km/s (ECI)
        epoch: datetime,
        time_points: List[datetime],
        config: PropagationConfig
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从初始状态传播到指定时间点
        
        Args:
            initial_state: 初始状态向量 [6] (ECI坐标, km/km_s)
            epoch: 初始状态历元
            time_points: 目标时间点列表
            config: 传播配置
            
        Returns:
            positions: [T, 3] 位置序列 (km)
            velocities: [T, 3] 速度序列 (km/s)
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查后端是否可用"""
        pass


class PoliastroBackend(HPOPBackend):
    """基于 Poliastro 的数值传播后端（兼容 0.7.x 和更新版本）。"""
    
    # 物理常数
    _GM = 398600.4418  # km³/s²
    _J2 = 1.08263e-3
    _RE = 6378.137  # km
    
    def is_available(self) -> bool:
        return _POLIASTRO_AVAILABLE
    
    def _j2_perturbation(self, t0, state, k):
        """J2摄动加速度 (内置实现，兼容所有poliastro版本)"""
        r = state[:3]
        r_mag = np.linalg.norm(r)
        z2 = r[2]**2
        r2 = r_mag**2
        
        factor = 1.5 * self._J2 * k * self._RE**2 / r_mag**5
        ax = factor * r[0] * (5 * z2 / r2 - 1)
        ay = factor * r[1] * (5 * z2 / r2 - 1)
        az = factor * r[2] * (5 * z2 / r2 - 3)
        
        return np.array([ax, ay, az])
    
    def _drag_perturbation(self, t0, state, k, prop_config):
        """大气阻力摄动加速度（ECI，km/s²）。"""
        return _exponential_drag_acceleration(
            state[:3], state[3:], prop_config, self._RE
        )
    
    def propagate(
        self,
        initial_state: np.ndarray,
        epoch: datetime,
        time_points: List[datetime],
        prop_config: PropagationConfig
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_available():
            raise RuntimeError("Poliastro 未安装")
        
        initial_state = _validate_initial_state(initial_state)
        epoch = _as_utc_datetime(epoch, name="epoch")
        time_points = _normalize_time_points(time_points)
        if not time_points:
            return np.empty((0, 3)), np.empty((0, 3))

        k = self._GM  # 引力常数
        
        # 构建摄动加速度函数
        def perturbation_accel(t0, state, k):
            """组合摄动加速度 (km/s²)"""
            accel = np.zeros(3)
            
            if prop_config.include_j2:
                accel += self._j2_perturbation(t0, state, k)
            
            if prop_config.include_drag:
                accel += self._drag_perturbation(t0, state, k, prop_config)
            
            return accel
        
        # 使用分段传播策略处理长时间跨度
        # LEO卫星轨道周期约 90-100 分钟，每段传播2个轨道周期较为稳定
        MAX_SEGMENT_SECONDS = 12000.0  # 约 3.3 小时 / 段
        
        # Compute offsets from the epoch while preserving caller order.
        # Propagate two independent branches from the epoch. A single sorted
        # walk is wrong for mixed negative/positive targets: after a backward
        # step, a forward step would start from the numerical backward result
        # rather than from the epoch state.
        relative_seconds = np.array(
            [(time_point - epoch).total_seconds() for time_point in time_points],
            dtype=float,
        )
        states = np.empty((len(time_points), 6), dtype=float)
        zero_indices = np.flatnonzero(relative_seconds == 0.0)
        states[zero_indices] = initial_state

        def propagate_branch(indices: np.ndarray, *, reverse: bool) -> None:
            current_r = initial_state[:3].copy()
            current_v = initial_state[3:].copy()
            current_t = 0.0

            ordered_indices = sorted(
                indices.tolist(), key=lambda index: relative_seconds[index], reverse=reverse
            )
            for index in ordered_indices:
                target_dt = relative_seconds[index]
                remaining_dt = target_dt - current_t
                try:
                    while abs(remaining_dt) > MAX_SEGMENT_SECONDS:
                        segment_dt = (
                            MAX_SEGMENT_SECONDS if remaining_dt > 0 else -MAX_SEGMENT_SECONDS
                        )
                        current_r, current_v = cowell(
                            k, current_r, current_v, segment_dt,
                            ad=perturbation_accel, nsteps=5000,
                        )
                        current_t += segment_dt
                        remaining_dt = target_dt - current_t

                    if abs(remaining_dt) > 1e-6:
                        r_new, v_new = cowell(
                            k, current_r, current_v, remaining_dt,
                            ad=perturbation_accel, nsteps=5000,
                        )
                    else:
                        r_new, v_new = current_r.copy(), current_v.copy()

                    r_new = np.asarray(r_new, dtype=float)
                    v_new = np.asarray(v_new, dtype=float)
                    if not np.isfinite(r_new).all() or not np.isfinite(v_new).all():
                        raise FloatingPointError("integrator returned non-finite state values")
                except Exception as exc:
                    logger.error(
                        "Poliastro HPOP propagation failed at t=%.1fs; no approximate "
                        "fallback is returned: %s",
                        target_dt,
                        exc,
                    )
                    raise HPOPPropagationError(
                        f"Poliastro HPOP propagation failed at t={target_dt:.1f}s"
                    ) from exc

                states[index, :3] = r_new
                states[index, 3:] = v_new
                current_r, current_v, current_t = r_new, v_new, target_dt

        positive_indices = np.flatnonzero(relative_seconds > 0.0)
        negative_indices = np.flatnonzero(relative_seconds < 0.0)
        if positive_indices.size:
            propagate_branch(positive_indices, reverse=False)
        if negative_indices.size:
            propagate_branch(negative_indices, reverse=True)

        return states[:, :3], states[:, 3:]


class SimplifiedHPOPBackend(HPOPBackend):
    """
    简化的HPOP实现 (无外部依赖)
    
    使用 scipy 实现 J2+阻力 摄动的数值积分。
    精度低于完整HPOP，但足以验证架构和生成训练数据。
    """
    
    def __init__(self):
        self._GM = config.GM  # km³/s²
        self._J2 = 1.08263e-3
        self._RE = 6378.137  # km
    
    def is_available(self) -> bool:
        try:
            from scipy.integrate import solve_ivp
            return True
        except ImportError:
            return False
    
    def _drag_perturbation(
        self, state: np.ndarray, prop_config: PropagationConfig
    ) -> np.ndarray:
        return _exponential_drag_acceleration(
            state[:3], state[3:], prop_config, self._RE
        )

    def propagate(
        self,
        initial_state: np.ndarray,
        epoch: datetime,
        time_points: List[datetime],
        prop_config: PropagationConfig
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_available():
            raise HPOPPropagationError("Simplified HPOP backend requires scipy")

        from scipy.integrate import solve_ivp

        initial_state = _validate_initial_state(initial_state)
        epoch = _as_utc_datetime(epoch, name="epoch")
        time_points = _normalize_time_points(time_points)
        if not time_points:
            return np.empty((0, 3)), np.empty((0, 3))

        def eom(t, state):
            """运动方程 (含J2+阻力)。"""
            r = state[:3]
            v = state[3:]
            r_mag = np.linalg.norm(r)
            if r_mag == 0.0:
                raise ValueError("cannot propagate a zero-radius state")

            # 二体加速度
            a_twobody = -self._GM * r / r_mag**3

            # J2 摄动
            a_j2 = np.zeros(3)
            if prop_config.include_j2:
                z2 = r[2]**2
                r2 = r_mag**2
                factor = 1.5 * self._J2 * self._GM * self._RE**2 / r_mag**5
                a_j2[0] = factor * r[0] * (5 * z2 / r2 - 1)
                a_j2[1] = factor * r[1] * (5 * z2 / r2 - 1)
                a_j2[2] = factor * r[2] * (5 * z2 / r2 - 3)

            a_drag = np.zeros(3)
            if prop_config.include_drag:
                a_drag = self._drag_perturbation(state, prop_config)

            return np.concatenate([v, a_twobody + a_j2 + a_drag])

        # solve_ivp interprets its initial state as the state at the first
        # t_span endpoint. Run forward and backward branches independently so
        # initial_state is always the state at t=0 (the epoch).
        relative_seconds = np.array(
            [(time_point - epoch).total_seconds() for time_point in time_points],
            dtype=float,
        )
        states = np.empty((len(time_points), 6), dtype=float)
        zero_indices = np.flatnonzero(relative_seconds == 0.0)
        states[zero_indices] = initial_state

        def solve_branch(indices: np.ndarray, *, reverse: bool) -> None:
            unique_times = np.unique(relative_seconds[indices])
            evaluation_times = unique_times[::-1] if reverse else unique_times
            end_time = float(evaluation_times[-1])

            try:
                sol = solve_ivp(
                    eom,
                    (0.0, end_time),
                    initial_state,
                    method=prop_config.integrator,
                    t_eval=evaluation_times,
                    rtol=prop_config.rtol,
                    atol=prop_config.atol,
                )
            except Exception as exc:
                direction = "backward" if reverse else "forward"
                logger.error(
                    "Simplified HPOP %s integration failed; no approximate fallback "
                    "is returned: %s",
                    direction,
                    exc,
                )
                raise HPOPPropagationError(
                    f"Simplified HPOP {direction} integration failed"
                ) from exc

            if not sol.success:
                logger.error(
                    "Simplified HPOP integration failed; no approximate fallback is "
                    "returned: %s",
                    sol.message,
                )
                raise HPOPPropagationError(
                    f"Simplified HPOP integration failed: {sol.message}"
                )
            if sol.y.shape != (6, len(evaluation_times)) or not np.isfinite(sol.y).all():
                raise HPOPPropagationError(
                    "Simplified HPOP integration returned incomplete or non-finite output"
                )

            state_by_time = {
                float(time_value): sol.y[:, column]
                for column, time_value in enumerate(evaluation_times)
            }
            for index in indices:
                states[index] = state_by_time[float(relative_seconds[index])]

        positive_indices = np.flatnonzero(relative_seconds > 0.0)
        negative_indices = np.flatnonzero(relative_seconds < 0.0)
        if positive_indices.size:
            solve_branch(positive_indices, reverse=False)
        if negative_indices.size:
            solve_branch(negative_indices, reverse=True)

        return states[:, :3], states[:, 3:]

class HPOPPropagator:
    """
    HPOP传播器统一接口
    
    自动选择可用的后端，提供一致的API。
    """
    
    def __init__(self, backend: str = 'auto', prop_config: PropagationConfig = None):
        """
        Args:
            backend: 'auto', 'poliastro', 'simplified', 'orekit'
            prop_config: 传播配置
        """
        self.config = prop_config or PropagationConfig()
        self._backend = self._select_backend(backend)
        self._last_effective_config: Optional[PropagationConfig] = None
        logger.info(f"HPOP传播器初始化: 使用 {self._backend.__class__.__name__}")
    
    def _select_backend(self, backend: str) -> HPOPBackend:
        """选择可用的后端"""
        backends = {
            'poliastro': PoliastroBackend,
            'simplified': SimplifiedHPOPBackend,
        }

        # GMAT is intentionally opt-in.  ``auto`` remains deterministic across
        # machines that do and do not have the external GMAT distribution.
        if backend == 'gmat':
            try:
                from gmat_propagator import GMATBackend
            except ImportError as exc:
                raise RuntimeError("GMAT backend module is unavailable") from exc
            gmat_backend = GMATBackend()
            if not gmat_backend.is_available():
                raise RuntimeError(
                    "GMAT backend is unavailable; check GMAT_ROOT/GMAT_EXECUTABLE"
                )
            return gmat_backend
        
        if backend == 'auto':
            # 优先级: poliastro > simplified
            for name in ['poliastro', 'simplified']:
                b = backends[name]()
                if b.is_available():
                    return b
            raise RuntimeError("没有可用的HPOP后端")
        
        if backend not in backends:
            raise ValueError(f"未知后端: {backend}. 可选: {list(backends.keys())}")
        
        b = backends[backend]()
        if not b.is_available():
            raise RuntimeError(f"后端 {backend} 不可用")
        return b

    @property
    def backend_name(self) -> str:
        return str(
            getattr(
                self._backend,
                'backend_name',
                self._backend.__class__.__name__.replace('Backend', '').lower(),
            )
        )

    def validate_tle_label_generation(
        self, time_points: Optional[List[datetime]] = None
    ) -> None:
        """Run backend-specific preflight checks before worker processes start."""
        validator = getattr(self._backend, 'validate_tle_label_generation', None)
        if callable(validator):
            validator()
        coverage_validator = getattr(self._backend, 'validate_time_coverage', None)
        if time_points is not None and callable(coverage_validator):
            normalized_times = _normalize_time_points(time_points)
            if self.backend_name.startswith('gmat'):
                coverage_validator(normalized_times, self.config)
            else:
                coverage_validator(normalized_times)

    def get_provenance(self) -> Dict[str, object]:
        """Return provenance from the actual backend execution, not global intent."""
        provenance = getattr(self._backend, 'last_provenance', None)
        if isinstance(provenance, dict) and provenance:
            return dict(provenance)
        effective_config = getattr(self, '_last_effective_config', None) or self.config
        backend_version = (
            _POLIASTRO_VERSION
            if self.backend_name.lower().startswith('poliastro')
            else f"project_simplified_v{HPOP_ADAPTER_VERSION}"
        )
        force_payload = {
            'adapter_version': HPOP_ADAPTER_VERSION,
            'backend': self.backend_name,
            'backend_version': backend_version,
            'propagation_config': asdict(effective_config),
        }
        force_fingerprint = hashlib.sha256(
            json.dumps(force_payload, sort_keys=True, separators=(',', ':')).encode(
                'utf-8'
            )
        ).hexdigest()
        return {
            'backend': self.backend_name,
            'backend_version': backend_version,
            'adapter_version': HPOP_ADAPTER_VERSION,
            'label_source': 'hpop',
            'label_quality': 'synthetic_tle_seeded',
            'state_frame': str(getattr(config, 'COORDINATE_FRAME', 'GCRS')),
            'native_state_frame': str(getattr(config, 'COORDINATE_FRAME', 'GCRS')),
            'baseline_frame': str(getattr(config, 'COORDINATE_FRAME', 'GCRS')),
            'time_scale': str(getattr(config, 'TIME_SCALE', 'UTC')),
            'state_units': 'km,km/s',
            'force_model_fingerprint': force_fingerprint,
            'force_model_config': force_payload,
        }

    def _effective_config(self, sat_name: str) -> PropagationConfig:
        estimated_params = estimate_spacecraft_params(sat_name)
        return replace(self.config, **estimated_params) if estimated_params else self.config
    
    def propagate_from_tle(
        self,
        tle_line1: str,
        tle_line2: str,
        sat_name: str,
        time_points: List[datetime]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从TLE开始，使用HPOP传播
        
        流程: TLE → SGP4(epoch) → HPOP(time_points)
        
        Args:
            tle_line1: TLE第一行
            tle_line2: TLE第二行
            sat_name: 卫星名称
            time_points: 目标时间点
            
        Returns:
            positions: [T, 3] km
            velocities: [T, 3] km/s
        """
        prop_config = self._effective_config(sat_name)
        self._last_effective_config = prop_config

        specialized = getattr(self._backend, 'propagate_from_tle', None)
        if callable(specialized):
            return specialized(
                tle_line1,
                tle_line2,
                sat_name,
                _normalize_time_points(time_points),
                prop_config,
            )

        from skyfield.api import load, EarthSatellite
        
        ts = load.timescale()
        sat = EarthSatellite(tle_line1, tle_line2, sat_name, ts)
        
        # 从TLE获取epoch时刻的状态作为HPOP起点
        # TLE epoch Julian dates are UTC, not TT. EarthSatellite.epoch is
        # built by Skyfield on the UTC scale while preserving the TLE epoch.
        epoch_skyfield = sat.epoch
        geocentric = sat.at(epoch_skyfield)
        
        initial_state = np.concatenate([
            geocentric.position.km,
            geocentric.velocity.km_per_s
        ])
        
        # 将epoch转换为datetime (确保时区正确)
        epoch_dt = epoch_skyfield.utc_datetime()
        
        # 确保时间点有时区信息
        time_points_tz = _normalize_time_points(time_points)
        
        return self._backend.propagate(initial_state, epoch_dt, time_points_tz, prop_config)
    
    def propagate_from_state(
        self,
        initial_state: np.ndarray,
        epoch: datetime,
        time_points: List[datetime]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从状态向量开始传播
        
        Args:
            initial_state: [6] 初始状态 (km, km/s)
            epoch: 初始时刻
            time_points: 目标时间点
        """
        epoch = _as_utc_datetime(epoch, name="epoch")
        time_points = _normalize_time_points(time_points)
        self._last_effective_config = self.config
        return self._backend.propagate(initial_state, epoch, time_points, self.config)
    
    def compute_sgp4_hpop_residual(
        self,
        tle_line1: str,
        tle_line2: str,
        sat_name: str,
        time_points: List[datetime]
    ) -> Dict[str, np.ndarray]:
        """
        计算SGP4与HPOP之间的差异
        
        这是STGNN要学习的目标！
        
        Returns:
            dict with keys:
                - sgp4_positions: [T, 3]
                - sgp4_velocities: [T, 3]
                - hpop_positions: [T, 3]
                - hpop_velocities: [T, 3]
                - residual_positions: [T, 3] (hpop - sgp4)
                - residual_velocities: [T, 3] (hpop - sgp4)
        """
        from skyfield.api import load, EarthSatellite
        
        ts = load.timescale()
        sat = EarthSatellite(tle_line1, tle_line2, sat_name, ts)
        
        # SGP4传播
        time_points_utc = _normalize_time_points(time_points)
        sgp4_pos, sgp4_vel = [], []
        for tp in time_points_utc:
            t = ts.from_datetime(tp)
            geocentric = sat.at(t)
            sgp4_pos.append(geocentric.position.km)
            sgp4_vel.append(geocentric.velocity.km_per_s)
        
        sgp4_positions = np.array(sgp4_pos)
        sgp4_velocities = np.array(sgp4_vel)
        
        specialized = getattr(self._backend, 'propagate_from_tle_with_baseline', None)
        if callable(specialized):
            prop_config = self._effective_config(sat_name)
            self._last_effective_config = prop_config
            (
                native_hpop_positions,
                native_hpop_velocities,
                backend_sgp4_positions,
                backend_sgp4_velocities,
            ) = specialized(
                tle_line1,
                tle_line2,
                sat_name,
                time_points_utc,
                prop_config,
            )
            native_hpop_positions = np.asarray(native_hpop_positions, dtype=np.float64)
            native_hpop_velocities = np.asarray(native_hpop_velocities, dtype=np.float64)
            backend_sgp4_positions = np.asarray(
                backend_sgp4_positions, dtype=np.float64
            )
            backend_sgp4_velocities = np.asarray(
                backend_sgp4_velocities, dtype=np.float64
            )
            expected_shape = sgp4_positions.shape
            native_arrays = {
                'GMAT high positions': native_hpop_positions,
                'GMAT high velocities': native_hpop_velocities,
                'GMAT SGP4 positions': backend_sgp4_positions,
                'GMAT SGP4 velocities': backend_sgp4_velocities,
            }
            invalid_shapes = {
                name: value.shape
                for name, value in native_arrays.items()
                if value.shape != expected_shape
            }
            if invalid_shapes:
                raise HPOPPropagationError(
                    f"GMAT state arrays violate expected shape {expected_shape}: {invalid_shapes}"
                )
            position_delta = np.linalg.norm(
                backend_sgp4_positions - sgp4_positions, axis=-1
            )
            velocity_delta = np.linalg.norm(
                backend_sgp4_velocities - sgp4_velocities, axis=-1
            )
            position_tolerance = float(
                getattr(self._backend.settings, 'sgp4_position_tolerance_km', 0.1)
            )
            velocity_tolerance = float(
                getattr(self._backend.settings, 'sgp4_velocity_tolerance_km_s', 1e-4)
            )
            max_position_delta = float(position_delta.max()) if position_delta.size else 0.0
            max_velocity_delta = float(velocity_delta.max()) if velocity_delta.size else 0.0
            if (
                not np.isfinite(position_delta).all()
                or not np.isfinite(velocity_delta).all()
                or max_position_delta > position_tolerance
                or max_velocity_delta > velocity_tolerance
            ):
                raise HPOPPropagationError(
                    "GMAT SPICESGP4 versus Skyfield SGP4 implementation/frame/time "
                    "discrepancy exceeds the differential co-registration tolerance: "
                    f"max_position_delta_km={max_position_delta:.6g}, "
                    f"max_velocity_delta_km_s={max_velocity_delta:.6g}"
                )
            # Compute the numerical-model delta entirely inside GMAT's native
            # EarthICRF/time chain, then anchor that differential correction to
            # the canonical Skyfield GCRS baseline.  This prevents the measured
            # EarthICRF/GCRS implementation offset from becoming a learned label.
            hpop_positions = sgp4_positions + (
                native_hpop_positions - backend_sgp4_positions
            )
            hpop_velocities = sgp4_velocities + (
                native_hpop_velocities - backend_sgp4_velocities
            )
            provenance = getattr(self._backend, '_last_provenance', None)
            if isinstance(provenance, dict):
                provenance['sgp4_alignment_max_position_km'] = float(
                    max_position_delta
                )
                provenance['sgp4_alignment_max_velocity_km_s'] = float(
                    max_velocity_delta
                )
                provenance['state_frame'] = 'GCRS'
                provenance['baseline_frame'] = 'GCRS'
                provenance['native_residual_frame'] = 'EarthICRF'
                provenance['frame_transform'] = (
                    'differential_coregistration:'
                    'skyfield_gcrs_sgp4_plus_gmat_earthicrf_high_minus_gmat_spicesgp4'
                )
                provenance['baseline_source'] = (
                    'skyfield_sgp4_after_gmat_implementation_frame_time_check'
                )
                provenance['alignment_check_is_orbit_truth_validation'] = False
        else:
            # HPOP传播 (从TLE epoch开始)
            hpop_positions, hpop_velocities = self.propagate_from_tle(
                tle_line1, tle_line2, sat_name, time_points_utc
            )
        
        return {
            'sgp4_positions': sgp4_positions,
            'sgp4_velocities': sgp4_velocities,
            'hpop_positions': hpop_positions,
            'hpop_velocities': hpop_velocities,
            'residual_positions': hpop_positions - sgp4_positions,
            'residual_velocities': hpop_velocities - sgp4_velocities,
        }


# 便捷函数
def get_hpop_propagator(backend: str = 'auto') -> HPOPPropagator:
    """获取HPOP传播器实例"""
    return HPOPPropagator(backend=backend)


def check_hpop_backends() -> Dict[str, bool]:
    """检查可用的HPOP后端"""
    try:
        from gmat_propagator import GMATBackend

        gmat_available = GMATBackend().is_available()
    except Exception:
        gmat_available = False
    return {
        'poliastro': _POLIASTRO_AVAILABLE,
        'simplified': SimplifiedHPOPBackend().is_available(),
        'gmat': gmat_available,
        'orekit': _OREKIT_AVAILABLE,
    }
