"""
数据集模块
包含卫星数据集和批处理函数

重构后的数据结构 (USE_HPOP_LABELS=True):
- positions: 数值传播轨道 (合成训练目标)
- velocities: 数值传播速度
- sgp4_positions: SGP4基线 (用于残差计算)
- sgp4_velocities: SGP4速度基线
- hpop_positions: 原始HPOP结果 (可选，用于调试)

STGNN学习目标: positions - sgp4_positions = 数值传播器差异
该差异不等同于真实轨道误差，除非标签已由外部精密星历验证。
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import pandas as pd
from typing import Dict, List, Optional
from config import logger, config
from label_contracts import residual_label_contract

# 导入图构建器类型
from graph_construction import SatelliteGraphBuilder
from feature_engineering import broadcast_weather_features, get_space_weather_features


class NumericalLabelContractError(ValueError):
    """Numerical labels failed a contract that must not be downgraded."""


def requires_strict_numerical_admission(frame: pd.DataFrame) -> bool:
    """Return whether rejected labels must fail instead of becoming absolute.

    Any declared numerical source (legacy HPOP, GMAT, or precise ephemeris)
    is strict. Checking independent state/provenance markers also prevents a
    malformed row from being laundered merely by dropping ``label_source``.
    """

    if frame is None or frame.empty:
        return False

    def _values(column: str) -> set[str]:
        if column not in frame.columns:
            return set()
        return {
            str(value).strip().lower()
            for value in frame[column].dropna().tolist()
            if str(value).strip()
        }

    sources = _values("label_source")
    backends = _values("propagator_backend")
    qualities = _values("label_quality")
    if any(source != "sgp4_absolute" for source in sources):
        return True
    if any(
        column in frame.columns and frame[column].notna().any()
        for column in (
            "hpop_positions",
            "hpop_velocities",
            "numerical_positions",
            "numerical_velocities",
        )
    ):
        return True
    if any("gmat" in backend for backend in backends):
        return True
    if any(
        "experimental" in quality
        or quality.startswith("validated_precise")
        for quality in qualities
    ):
        return True

    gmat_markers = (
        "native_residual_frame",
        "frame_transform",
        "force_model_fingerprint",
        "sgp4_alignment_max_position_km",
        "sgp4_alignment_max_velocity_km_s",
        "alignment_check_is_orbit_truth_validation",
    )
    return any(
        column in frame.columns and frame[column].notna().any()
        for column in gmat_markers
    )


class SatelliteDataset(Dataset):
    """卫星数据集，支持带明确来源的数值传播残差标签。"""
    # 提供健壮的类级默认属性，避免旧实例/特殊构造路径下缺失属性导致的 AttributeError
    has_baseline: bool = False
    has_hpop: bool = False  # 是否包含数值传播结果
    has_hpop_labels: bool = False
    data_representation: str = 'absolute'
    
    def __init__(
        self,
        satellites_df: pd.DataFrame,
        graph_builder: SatelliteGraphBuilder,
        seq_len: int = None,
        pred_len: int = None,
        start_step: int = 0,
        end_step: int = None,
        force_absolute: bool = False,
        inference_representation: Optional[str] = None,
        input_mode: Optional[str] = None,
    ):
        """
        数据集初始化
        
        训练模式由 config.RESIDUAL_LEARNING 控制：
        - True: 残差学习 (需要 HPOP + SGP4 数据)
        - False: 绝对模式 (仅使用 positions/velocities)
        """
        self.satellites_df = satellites_df
        self.graph_builder = graph_builder
        self.seq_len = int(config.SEQ_LEN if seq_len is None else seq_len)
        self.pred_len = int(config.PRED_LEN if pred_len is None else pred_len)
        if self.seq_len <= 0 or self.pred_len <= 0:
            raise ValueError(
                f"seq_len and pred_len must be positive, got {self.seq_len}, {self.pred_len}"
            )
        self.allow_partial_horizon = bool(getattr(config, "ALLOW_PARTIAL_HORIZON", False))
        if self.allow_partial_horizon:
            min_ratio = float(getattr(config, "MIN_EFFECTIVE_PRED_RATIO", 0.5))
            min_ratio = min(max(min_ratio, 0.0), 1.0)
            self.min_effective_pred_len = max(1, int(math.ceil(self.pred_len * min_ratio)))
        else:
            self.min_effective_pred_len = self.pred_len
        self.graph_cache = {}
        # Per-time, per-satellite validity is kept separate from the numeric
        # state tensor.  Missing observations remain zero-valued and are
        # excluded through masks rather than copied from another satellite.
        self._state_validity = {}
        self.start_step = start_step
        if satellites_df.empty:
            self.end_step = 0
        elif end_step is None:
            self.end_step = len(satellites_df.iloc[0]['timestamps'])
        else:
            self.end_step = int(end_step)
        self.force_absolute = bool(force_absolute)
        if inference_representation is not None:
            inference_representation = str(inference_representation).lower()
            if inference_representation not in {'absolute', 'residual'}:
                raise ValueError(
                    "inference_representation must be 'absolute' or 'residual'"
                )
            if self.force_absolute and inference_representation != 'absolute':
                raise ValueError(
                    "force_absolute=True conflicts with residual inference representation"
                )
        self.inference_representation = inference_representation
        
        # 检查数据列可用性
        baseline_cols = {'sgp4_positions', 'sgp4_velocities'}
        hpop_cols = {'hpop_positions', 'hpop_velocities'}
        self.has_baseline = baseline_cols.issubset(set(self.satellites_df.columns))
        self.has_hpop = hpop_cols.issubset(set(self.satellites_df.columns))
        self.has_hpop_labels, self.label_contract_reason = residual_label_contract(
            self.satellites_df
        )
        if (
            not self.has_hpop_labels
            and requires_strict_numerical_admission(self.satellites_df)
        ):
            raise NumericalLabelContractError(
                "Numerical-label contract rejected; refusing to reinterpret the "
                f"dataset as absolute states: {self.label_contract_reason}"
            )
        
        # 日志显示数据源
        if self.has_hpop:
            logger.info(
                "Detected numerical-propagator columns; residual label contract: %s (%s)",
                "accepted" if self.has_hpop_labels else "rejected",
                self.label_contract_reason,
            )
        
        # 根据配置与调用方意图决定数据表示模式
        if self.inference_representation is not None:
            if self.inference_representation == 'residual' and not self.has_baseline:
                raise ValueError(
                    "Residual inference requires sgp4_positions and sgp4_velocities"
                )
            # Inference has no future truth labels.  Its representation is an
            # explicit checkpoint contract, so it must not be inferred from or
            # disguised as HPOP label provenance.
            self.data_representation = self.inference_representation
            logger.info(
                "Using explicit checkpoint inference representation: %s",
                self.data_representation,
            )
        elif self.force_absolute:
            self.data_representation = 'absolute'
            if config.RESIDUAL_LEARNING and self.has_baseline:
                logger.info("force_absolute=True，已强制使用绝对模式（忽略残差表示）")
        elif config.RESIDUAL_LEARNING and self.has_baseline and self.has_hpop_labels:
            self.data_representation = 'residual'
        else:
            self.data_representation = 'absolute'
            if config.RESIDUAL_LEARNING:
                logger.warning(
                    "RESIDUAL_LEARNING is enabled but the numerical-label contract was "
                    "rejected (%s); falling back to absolute mode.",
                    self.label_contract_reason,
                )

        supported_input_modes = {'sgp4_absolute', 'residual_history', 'target_absolute'}
        if input_mode is None:
            if self.inference_representation is not None:
                # Missing input metadata identifies a legacy checkpoint.  Keep
                # its historic semantics so the service can reject unavailable
                # observation residuals instead of silently changing the model.
                input_mode = (
                    'residual_history'
                    if self.data_representation == 'residual'
                    else 'target_absolute'
                )
            elif self.data_representation == 'residual':
                input_mode = str(getattr(config, 'MODEL_INPUT_MODE', 'sgp4_absolute'))
            else:
                input_mode = 'target_absolute'
        input_mode = str(input_mode).strip().lower()
        if input_mode not in supported_input_modes:
            raise ValueError(
                f"Unsupported input_mode={input_mode!r}; expected one of "
                f"{sorted(supported_input_modes)}"
            )
        if input_mode in {'sgp4_absolute', 'residual_history'} and not self.has_baseline:
            raise ValueError(f"input_mode={input_mode!r} requires SGP4 baseline columns")
        if input_mode == 'residual_history' and self.data_representation != 'residual':
            raise ValueError("residual_history input requires a residual target representation")
        self.input_mode = input_mode
        self.task_mode = str(getattr(config, 'TASK_MODE', 'tle_only')).strip().lower()
        if self.task_mode not in {'tle_only', 'tracking_assisted'}:
            raise ValueError(
                "TASK_MODE must be 'tle_only' or 'tracking_assisted', "
                f"got {self.task_mode!r}"
            )
        if self.task_mode == 'tle_only' and self.input_mode == 'residual_history':
            message = (
                "input_mode=residual_history requires observed/numerical history and is not "
                "deployable from TLE alone; use TASK_MODE='tracking_assisted'"
            )
            if self.inference_representation is None:
                raise ValueError(message)
            logger.warning(message)
        self.graph_state_source = 'sgp4_absolute' if self.has_baseline else 'target_absolute'

        # [CRITICAL BUG FIX] 在初始化时锁定归一化状态和尺度，避免受全局config动态变化影响
        self.normalize_state = config.SCALE.NORMALIZE_STATE
        if self.normalize_state:
            if self.data_representation == 'residual':
                self.position_scale = config.SCALE.POS_RESIDUAL_STD
                self.velocity_scale = config.SCALE.VEL_RESIDUAL_STD
                mode_log = 'residual'
            else:  # 'absolute'
                self.position_scale = config.SCALE.POS_LEO_MEAN
                self.velocity_scale = config.SCALE.VEL_LEO_MEAN
                mode_log = 'absolute'
            logger.info(
                f"数据归一化已启用（{mode_log} 模式）。"
                f"锁定的位置尺度: {self.position_scale:.2f} km, "
                f"锁定的速度尺度: {self.velocity_scale:.2f} km/s"
            )
            if self.input_mode == 'residual_history':
                self.input_position_scale = config.SCALE.POS_RESIDUAL_STD
                self.input_velocity_scale = config.SCALE.VEL_RESIDUAL_STD
            else:
                self.input_position_scale = config.SCALE.POS_LEO_MEAN
                self.input_velocity_scale = config.SCALE.VEL_LEO_MEAN
        else:
            # 如果禁用归一化，尺度设置为1.0，操作无效化
            self.position_scale = 1.0
            self.velocity_scale = 1.0
            self.input_position_scale = 1.0
            self.input_velocity_scale = 1.0
            logger.info("数据归一化已禁用。")
        
        if self.satellites_df.empty:
            raise ValueError("卫星数据不能为空")
        
        self.total_steps = self.end_step - self.start_step
        required_steps = self.seq_len + self.min_effective_pred_len
        if self.total_steps < required_steps:
            raise ValueError(f"时间步数不足，需要{required_steps}，实际{self.total_steps}")
    
        # [PERFORMANCE FIX] 预处理和堆叠所有状态数据
        self.states = self._precompute_states('positions', 'velocities')
        if self.has_baseline:
            self.sgp4_baseline_states = self._precompute_states('sgp4_positions', 'sgp4_velocities')
        
        # 基于可用状态步数，必要时收缩 end_step，确保时间窗口不越界
        available_steps = int(self.states.shape[0])
        if self.has_baseline:
            available_steps = min(available_steps, int(self.sgp4_baseline_states.shape[0]))
        desired_span = self.end_step - self.start_step
        if desired_span > available_steps:
            logger.warning(
                "时间线长度(%s)超过可用状态步数(%s)，自动截断以对齐。",
                desired_span, available_steps
            )
            self.end_step = self.start_step + available_steps
            self.total_steps = self.end_step - self.start_step

        # Align state tensors and their validity masks after any truncation.
        self.states = self.states[:available_steps]
        self._state_validity['positions'] = self._state_validity['positions'][:available_steps]
        if self.has_baseline:
            self.sgp4_baseline_states = self.sgp4_baseline_states[:available_steps]
            self._state_validity['sgp4_positions'] = self._state_validity['sgp4_positions'][:available_steps]

        self.target_node_validity = self._state_validity['positions'].copy()
        if self.data_representation == 'residual' and self.has_baseline:
            self.target_node_validity &= self._state_validity['sgp4_positions']
        if self.input_mode == 'sgp4_absolute':
            self.input_node_validity = self._state_validity['sgp4_positions'].copy()
        elif self.input_mode == 'residual_history':
            self.input_node_validity = (
                self._state_validity['positions'] & self._state_validity['sgp4_positions']
            )
        else:
            self.input_node_validity = self._state_validity['positions'].copy()
        # Backward-compatible aggregate validity used by older callers.
        self.node_validity = self.input_node_validity & self.target_node_validity

        # 截断后再次校验窗口长度，避免 __len__ 返回负值
        if self.total_steps < required_steps:
            raise ValueError(
                f"时间步数不足，需要{required_steps}，实际{self.total_steps}"
            )

        # 现在再预计算图，确保按截断后的 end_step 构建
        self._precompute_graphs()

        self.include_space_weather = bool(getattr(config, "INCLUDE_SPACE_WEATHER_FEATURES", False))
        self.space_weather_feature_names = tuple(
            getattr(config, "SPACE_WEATHER_FEATURES", ("f107", "Ap"))
        )
        timeline_full = self._extract_reference_timeline()
        # 仅截取与 states 对齐的时间段
        self._timeline = timeline_full[self.start_step:self.end_step] if timeline_full else []
        self.space_weather_data = None

        if self.include_space_weather and self._timeline:
            try:
                self.space_weather_data = get_space_weather_features(
                    self._timeline, self.space_weather_feature_names
                )
                logger.info(
                    "Space weather features prepared with shape %s",
                    self.space_weather_data.shape,
                )
            except Exception as exc:
                logger.warning("Space weather feature generation failed: %s", exc)
                self.space_weather_data = None

    def _precompute_states(self, pos_key: str, vel_key: str) -> np.ndarray:
        """一次性堆叠所有卫星的状态数据以提高性能"""
        pos_list = self.satellites_df[pos_key].tolist()
        vel_list = self.satellites_df[vel_key].tolist()
        
        pos_padded = []
        vel_padded = []
        source_indices = []
        
        for source_index, (p, v) in enumerate(zip(pos_list, vel_list)):
            # 转换为numpy数组
            p_arr = np.array(p) if not isinstance(p, np.ndarray) else p
            v_arr = np.array(v) if not isinstance(v, np.ndarray) else v
            
            # 处理不同的数组格式:
            # 1. dtype=object 的数组，每个元素是[x,y,z] -> 需要stack成[T, 3]
            # 2. 已经是[T, 3]的数组 -> 直接使用
            # 3. 扁平化的[T*3]数组 -> reshape成[T, 3]
            
            if p_arr.dtype == object:
                # 每个元素是一个数组，需要stack
                try:
                    p_arr = np.stack([np.array(item) for item in p_arr])  # [T, 3]
                    v_arr = np.stack([np.array(item) for item in v_arr])  # [T, 3]
                except Exception as e:
                    logger.warning(f"无法stack object数组: {e}，跳过该卫星")
                    continue
            elif p_arr.ndim == 1:
                # 1D数组，尝试reshape
                if len(p_arr) % 3 != 0 or getattr(v_arr, 'size', 0) % 3 != 0:
                    logger.warning(f"位置数组长度 {len(p_arr)} 不是3的倍数，跳过该卫星")
                    continue
                p_arr = p_arr.reshape(-1, 3)  # [T*3] -> [T, 3]
                v_arr = v_arr.reshape(-1, 3)  # [T*3] -> [T, 3]
            elif p_arr.ndim == 2 and p_arr.shape[1] == 3:
                # 已经是正确形状[T, 3]
                pass
            else:
                logger.warning(f"未知的数组格式: shape={p_arr.shape}, dtype={p_arr.dtype}，跳过该卫星")
                continue
            
            try:
                p_arr = np.asarray(p_arr, dtype=np.float32)
                v_arr = np.asarray(v_arr, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                logger.warning("无法转换卫星状态为浮点数组: %s", exc)
                continue
            if v_arr.ndim != 2 or v_arr.shape != p_arr.shape or p_arr.shape[1] != 3:
                logger.warning(
                    "位置/速度状态形状不一致，保留该卫星为零节点: pos=%s, vel=%s",
                    p_arr.shape,
                    v_arr.shape,
                )
                continue

            pos_padded.append(p_arr)
            vel_padded.append(v_arr)
            source_indices.append(source_index)
        
        if not pos_padded:
            fallback_len = len(self.satellites_df.iloc[0].get('timestamps', []))
            if fallback_len <= 0:
                raise ValueError("没有有效的卫星数据或时间轴可用于创建数据集")
            pos_padded = [np.zeros((fallback_len, 3), dtype=np.float32)]
            vel_padded = [np.zeros((fallback_len, 3), dtype=np.float32)]
            source_indices = [-1]
        
        # 确保所有序列长度一致（padding）
        max_len = max(len(p) for p in pos_padded)
        pos_final = []
        vel_final = []
        
        for p_arr, v_arr in zip(pos_padded, vel_padded):
            if len(p_arr) < max_len:
                pad_size = max_len - len(p_arr)
                p_arr = np.pad(p_arr, ((0, pad_size), (0, 0)), 'constant')
                v_arr = np.pad(v_arr, ((0, pad_size), (0, 0)), 'constant')
            pos_final.append(p_arr)
            vel_final.append(v_arr)
        
        # Stack valid rows, then place them back into their original DataFrame
        # positions.  Invalid/missing rows intentionally remain all-zero so
        # graph node indices never shift to another satellite's data.
        valid_pos = np.stack(pos_final, axis=0)  # [N_valid, T, 3]
        valid_vel = np.stack(vel_final, axis=0)  # [N_valid, T, 3]
        all_pos = np.zeros((len(self.satellites_df), max_len, 3), dtype=np.float32)
        all_vel = np.zeros((len(self.satellites_df), max_len, 3), dtype=np.float32)
        valid_source_indices = [index for index in source_indices if index >= 0]
        if valid_source_indices:
            all_pos[valid_source_indices] = valid_pos[:len(valid_source_indices)]
            all_vel[valid_source_indices] = valid_vel[:len(valid_source_indices)]
        
        # [CRITICAL BUG FIX] 确保数组类型是float而不是object
        all_pos = all_pos.astype(np.float32, copy=False)
        all_vel = all_vel.astype(np.float32, copy=False)
        
        # Concatenate along feature dimension: [N, T, 3] + [N, T, 3] -> [N, T, 6]
        all_states = np.concatenate([all_pos, all_vel], axis=-1)  # [N, T, 6]
        validity = np.isfinite(all_states).all(axis=-1) & np.any(
            np.abs(all_states) > 1e-10,
            axis=-1,
        )
        # Never pass NaN/Inf through a model.  Those entries are represented
        # as zeros and marked invalid in the corresponding mask.
        all_states = np.nan_to_num(all_states, nan=0.0, posinf=0.0, neginf=0.0)

        # Transpose to [T, N, 6] and crop to this dataset's global window.
        states = all_states.transpose(1, 0, 2)
        validity = validity.transpose(1, 0)
        self._state_validity[pos_key] = validity[self.start_step:self.end_step]
        return states[self.start_step:self.end_step]

    def __len__(self):
        required_pred = self.min_effective_pred_len if self.allow_partial_horizon else self.pred_len
        return max(0, self.total_steps - self.seq_len - required_pred + 1)

    def _precompute_graphs(self):
        logger.info("开始预计算图结构...")
        for t in range(self.start_step, self.end_step):
            try:
                local_t = t - self.start_step
                valid_nodes = np.flatnonzero(self.input_node_validity[local_t])
                if valid_nodes.size < 2:
                    edge_index = torch.zeros((2, 0), dtype=torch.long)
                    edge_attr = torch.zeros(
                        (0, getattr(config, 'EDGE_ATTR_DIM', 1)), dtype=torch.float
                    )
                else:
                    # Build topology only from finite nodes.  This prevents an
                    # invalid observation from aborting the entire dataset and
                    # avoids letting zero placeholders consume KNN neighbours.
                    valid_df = self.satellites_df.iloc[valid_nodes]
                    graph_state_key = (
                        'sgp4_positions' if self.graph_state_source == 'sgp4_absolute'
                        else 'positions'
                    )
                    edge_index, edge_attr = self.graph_builder.build_graph_edges(
                        valid_df, t, graph_state_key
                    )
                    if edge_index.numel() > 0:
                        node_map = torch.as_tensor(
                            valid_nodes, dtype=torch.long, device=edge_index.device
                        )
                        edge_index = node_map[edge_index]
                self.graph_cache[t - self.start_step] = (edge_index, edge_attr)
            except Exception as e:
                logger.error(f"预计算时间步{t}的图时出错: {str(e)}")
                if bool(getattr(config, 'GRAPH_FAIL_FAST', True)):
                    raise
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, getattr(config, 'EDGE_ATTR_DIM', 1)), dtype=torch.float)
                self.graph_cache[t - self.start_step] = (edge_index, edge_attr)
        logger.info("图结构预计算完成")

    @staticmethod
    def _filter_invalid_node_edges(edge_index, edge_attr, node_validity: np.ndarray):
        """Drop graph edges incident to a missing node for one time step."""
        if not torch.is_tensor(edge_index) or edge_index.numel() == 0:
            return edge_index, edge_attr
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            return edge_index, edge_attr

        valid_nodes = torch.as_tensor(node_validity, dtype=torch.bool, device=edge_index.device)
        in_range = (
            (edge_index[0] >= 0)
            & (edge_index[1] >= 0)
            & (edge_index[0] < len(valid_nodes))
            & (edge_index[1] < len(valid_nodes))
        )
        keep = torch.zeros(edge_index.shape[1], dtype=torch.bool, device=edge_index.device)
        if bool(in_range.any()):
            valid_edges = edge_index[:, in_range]
            keep[in_range] = valid_nodes[valid_edges[0]] & valid_nodes[valid_edges[1]]

        filtered_index = edge_index[:, keep]
        if torch.is_tensor(edge_attr) and edge_attr.shape[0] == edge_index.shape[1]:
            return filtered_index, edge_attr[keep]
        return filtered_index, edge_attr
    
    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(f"索引{idx}超出范围")
        
        start_idx = self.start_step + idx
        input_end_idx = start_idx + self.seq_len
        target_end_idx = input_end_idx + self.pred_len
        if self.allow_partial_horizon:
            target_end_idx = min(target_end_idx, self.end_step)
        
        # 🔍 关键修复：检查索引是否超出范围
        if target_end_idx > self.end_step:
            raise IndexError(
                f"数据范围不足: idx={idx}, start_idx={start_idx}, "
                f"target_end_idx={target_end_idx}, end_step={self.end_step}, "
                f"dataset_len={len(self)}"
            )
        effective_pred_len = target_end_idx - input_end_idx
        min_required_pred = self.min_effective_pred_len if self.allow_partial_horizon else self.pred_len
        if effective_pred_len < min_required_pred:
            raise IndexError(
                f"预测窗口不足: effective_pred_len={effective_pred_len}, "
                f"required={min_required_pred}, idx={idx}"
            )

        # [PERFORMANCE FIX] 使用高效的切片操作
        input_features = self._get_features_from_precomputed(
            start_idx,
            input_end_idx,
            append_weather=True,
            feature_mode=self.input_mode,
            position_scale=self.input_position_scale,
            velocity_scale=self.input_velocity_scale,
        )
        target_features = self._get_features_from_precomputed(
            input_end_idx,
            target_end_idx,
            append_weather=False,
            feature_mode=(
                'residual_history'
                if self.data_representation == 'residual'
                else 'target_absolute'
            ),
            position_scale=self.position_scale,
            velocity_scale=self.velocity_scale,
        )

        local_start = start_idx - self.start_step
        local_input_end = input_end_idx - self.start_step
        local_target_end = target_end_idx - self.start_step
        input_node_mask = self.input_node_validity[local_start:local_input_end]
        target_node_mask = self.target_node_validity[local_input_end:local_target_end]
        # The model currently accepts a per-node mask, so a node is usable
        # only when every state in the input and target windows is valid.
        node_mask = input_node_mask.all(axis=0) & target_node_mask.all(axis=0)

        filtered_graphs = [
            self._filter_invalid_node_edges(
                self.graph_cache[t - self.start_step][0],
                self.graph_cache[t - self.start_step][1],
                input_node_mask[t - start_idx],
            )
            for t in range(start_idx, input_end_idx)
        ]
        edge_index_seq = [edge_index for edge_index, _ in filtered_graphs]
        edge_attr_seq = [edge_attr for _, edge_attr in filtered_graphs]

        sample = {
            'input_features': torch.tensor(input_features, dtype=torch.float),
            'target_features': torch.tensor(target_features, dtype=torch.float),
            'edge_index_seq': edge_index_seq,
            'edge_attr_seq': edge_attr_seq,
            'node_mask': torch.from_numpy(node_mask.astype(np.bool_, copy=False)),
            'input_node_mask': torch.from_numpy(input_node_mask.astype(np.bool_, copy=False)),
            'target_node_mask': torch.from_numpy(target_node_mask.astype(np.bool_, copy=False)),
        }

        if self.data_representation == 'residual' and self.has_baseline:
            sample['baseline_input_features'] = torch.tensor(
                self.sgp4_baseline_states[local_start:local_input_end],
                dtype=torch.float,
            )
            sample['baseline_target_features'] = torch.tensor(
                self.sgp4_baseline_states[local_input_end:local_target_end],
                dtype=torch.float,
            )

        return sample
    
    def _get_features_from_precomputed(
        self,
        start: int,
        end: int,
        append_weather: bool = True,
        feature_mode: Optional[str] = None,
        position_scale: Optional[float] = None,
        velocity_scale: Optional[float] = None,
    ) -> np.ndarray:
        """从预计算的张量中高效提取特征"""
        # 将全局时间索引映射到本地预计算数组索引（states 以 self.start_step 为原点）
        local_start = start - self.start_step
        local_end = end - self.start_step
        if local_start < 0 or local_end < 0:
            raise IndexError(f"局部索引为负: start={start}, end={end}, local_start={local_start}, local_end={local_end}, start_step={self.start_step}")
        if local_start >= self.states.shape[0] or local_end > self.states.shape[0]:
            logger.error(
                f"❌ 访问越界: start={start}, end={end}, local_start={local_start}, local_end={local_end}, states_len={self.states.shape[0]}"
            )
            # 返回空的占位，以便后续过滤该样本
            return np.zeros((0, self.states.shape[1], self.states.shape[2]), dtype=self.states.dtype)

        feature_mode = feature_mode or (
            'residual_history' if self.data_representation == 'residual' else 'target_absolute'
        )
        if feature_mode == 'sgp4_absolute':
            features = self.sgp4_baseline_states[local_start:local_end].copy()
        else:
            features = self.states[local_start:local_end].copy()  # 必须复制，因为我们可能会修改
        
        # 🔍 诊断：检查是否超出范围
        if end > self.end_step:
            logger.warning(f"⚠️ 索引超出范围: start={start}, end={end}, end_step={self.end_step}")
        
        if feature_mode == 'residual_history' and self.has_baseline and features.shape[0] > 0:
            baseline = self.sgp4_baseline_states[local_start:local_end]
            if baseline.shape[0] == features.shape[0]:
                features = features - baseline
            else:
                logger.warning(
                    f"Baseline切片长度不匹配，跳过残差减法: features={features.shape}, baseline={baseline.shape}, start={start}, end={end}"
                )

        # Missing/zero states are intentionally retained as zeros.  Their
        # corresponding validity masks are emitted by __getitem__ and prevent
        # them from contributing to graph messages, predictions, or loss.

        if self.normalize_state:
            features[..., :3] /= float(position_scale or self.position_scale)
            features[..., 3:] /= float(velocity_scale or self.velocity_scale)

        if append_weather and features.shape[0] > 0:
            features = self._append_space_weather(features, start, end)
        return features

    def _append_space_weather(self, features: np.ndarray, start: int, end: int) -> np.ndarray:
        if not self.include_space_weather or self.space_weather_data is None:
            return features

        # 使用局部索引切片已对齐的空间天气数组
        local_start = start - self.start_step
        local_end = end - self.start_step
        if local_start < 0 or local_end <= local_start:
            logger.warning(
                "Space weather 本地索引异常: local_start=%s, local_end=%s (start=%s, end=%s)",
                local_start, local_end, start, end
            )
            return features

        if local_end > len(self.space_weather_data):
            logger.warning(
                "Space weather timeline shorter than requested window (%s > %s); truncating.",
                local_end,
                len(self.space_weather_data),
            )
            local_end = len(self.space_weather_data)
            if local_end <= local_start:
                return features

        weather_slice = self.space_weather_data[local_start:local_end]
        if weather_slice.shape[0] != features.shape[0]:
            logger.warning(
                "Space weather slice length mismatch (expected %s, got %s)",
                features.shape[0],
                weather_slice.shape[0],
            )
            return features

        try:
            expanded = broadcast_weather_features(weather_slice, features.shape[1]).astype(
                np.float32, copy=False
            )
            return np.concatenate([features, expanded], axis=-1)
        except Exception as exc:
            logger.warning("Failed to append space weather features: %s", exc)
            return features

    def _extract_reference_timeline(self) -> List:
        if self.satellites_df.empty:
            return []
        timestamps = self.satellites_df.iloc[0].get('timestamps', [])
        if isinstance(timestamps, np.ndarray):
            return timestamps.tolist()
        if isinstance(timestamps, (list, tuple)):
            return list(timestamps)
        return list(timestamps) if timestamps is not None else []

def collate_fn(batch):
    """批处理函数 - 支持动态节点并增强鲁棒性"""
    # 过滤掉时间维长度为 0 的异常样本（可能由于越界切片导致）
    non_empty = [item for item in batch if item['input_features'].shape[0] > 0 and item['target_features'].shape[0] > 0]
    if len(non_empty) != len(batch):
        removed = len(batch) - len(non_empty)
        logger.warning(f"从批次中过滤掉 {removed} 个零长度样本 (input/target 时间维为0)；保留 {len(non_empty)} 个样本")
        batch = non_empty
    if not batch:
        raise RuntimeError("批次所有样本均为空，无法继续训练；请检查数据窗口索引与时间步设置")
    # 如果不允许部分预测窗口，则过滤掉预测长度不足的样本
    if not config.ALLOW_PARTIAL_HORIZON:
        full_len_batch = []
        for item in batch:
            pred_len_item = item['target_features'].shape[0]
            if pred_len_item >= config.PRED_LEN:
                full_len_batch.append(item)
        if not full_len_batch:
            # 若全部不足，保留原始 batch（避免空 batch ），否则使用过滤后的
            logger.warning("全部样本预测长度不足，回退使用原始批次并执行填充")
        else:
            batch = full_len_batch

    max_nodes = max(item['input_features'].shape[1] for item in batch)
    max_pred_len = max(item['target_features'].shape[0] for item in batch)

    input_features_padded = []
    target_features_padded = []
    node_masks = []
    input_node_masks = []
    target_node_masks = []

    include_baseline = any('baseline_input_features' in item for item in batch)

    if include_baseline:
        baseline_input_padded = []
        baseline_target_padded = []

    target_horizon_masks = []

    for item in batch:
        num_nodes = item['input_features'].shape[1]
        pad_nodes = max_nodes - num_nodes
        pred_len = item['target_features'].shape[0]
        pad_pred = max_pred_len - pred_len

        # 节点维度填充（第二维）
        padded_input = F.pad(item['input_features'], (0, 0, 0, pad_nodes))  # [S, max_nodes, F]
        # 预测长度填充（第一维）: 手动创建张量再拷贝，避免 F.pad 不支持首维填充
        if pad_pred > 0:
            new_target = torch.zeros(max_pred_len, num_nodes, item['target_features'].shape[2], dtype=item['target_features'].dtype)
            new_target[:pred_len] = item['target_features']
            # 节点维度再填充
            new_target = F.pad(new_target, (0, 0, 0, pad_nodes))  # [max_pred_len, max_nodes, F_tgt]
        else:
            new_target = F.pad(item['target_features'], (0, 0, 0, pad_nodes))  # 已是最大长度

        input_features_padded.append(padded_input)
        target_features_padded.append(new_target)

        item_node_mask = item.get('node_mask')
        if item_node_mask is None:
            item_node_mask = torch.ones(num_nodes, dtype=torch.bool)
        item_node_mask = item_node_mask.to(dtype=torch.bool)
        if item_node_mask.numel() != num_nodes:
            raise ValueError("样本 node_mask 的节点数与输入特征不一致")
        node_masks.append(torch.cat([
            item_node_mask,
            torch.zeros(pad_nodes, dtype=torch.bool)
        ]))

        input_node_mask = item.get('input_node_mask')
        if input_node_mask is None:
            input_node_mask = item_node_mask.unsqueeze(0).expand(
                item['input_features'].shape[0],
                -1,
            )
        input_node_mask = input_node_mask.to(dtype=torch.bool)
        if input_node_mask.shape != item['input_features'].shape[:2]:
            raise ValueError("样本 input_node_mask 的形状与输入特征不一致")
        input_node_masks.append(torch.cat([
            input_node_mask,
            torch.zeros(input_node_mask.shape[0], pad_nodes, dtype=torch.bool),
        ], dim=1))

        target_node_mask = item.get('target_node_mask')
        if target_node_mask is None:
            target_node_mask = item_node_mask.unsqueeze(0).expand(pred_len, -1)
        target_node_mask = target_node_mask.to(dtype=torch.bool)
        if target_node_mask.shape != item['target_features'].shape[:2]:
            raise ValueError("样本 target_node_mask 的形状与目标特征不一致")
        padded_target_node_mask = torch.zeros(max_pred_len, max_nodes, dtype=torch.bool)
        padded_target_node_mask[:pred_len, :num_nodes] = target_node_mask
        target_node_masks.append(padded_target_node_mask)
        horizon_mask = torch.cat([
            torch.ones(pred_len, dtype=torch.bool),
            torch.zeros(pad_pred, dtype=torch.bool)
        ])
        target_horizon_masks.append(horizon_mask)

        if include_baseline:
            baseline_input = item.get('baseline_input_features')
            baseline_target = item.get('baseline_target_features')
            if baseline_input is None or baseline_target is None:
                raise ValueError("批次中的样本基线信息不一致")
            padded_baseline_input = F.pad(baseline_input, (0, 0, 0, pad_nodes))
            if pad_pred > 0:
                new_baseline_target = torch.zeros(max_pred_len, num_nodes, baseline_target.shape[2], dtype=baseline_target.dtype)
                new_baseline_target[:pred_len] = baseline_target
                new_baseline_target = F.pad(new_baseline_target, (0, 0, 0, pad_nodes))
            else:
                new_baseline_target = F.pad(baseline_target, (0, 0, 0, pad_nodes))
            baseline_input_padded.append(padded_baseline_input)
            baseline_target_padded.append(new_baseline_target)

    input_features = torch.stack(input_features_padded)
    target_features = torch.stack(target_features_padded)
    node_mask = torch.stack(node_masks)

    edge_index_seq_batch = [item['edge_index_seq'] for item in batch]
    edge_attr_seq_batch = [item['edge_attr_seq'] for item in batch]
    
    seq_len = len(edge_index_seq_batch[0])
    edge_index_seq = [tuple(b[t] for b in edge_index_seq_batch) for t in range(seq_len)]
    
    # 安全地处理边属性
    edge_attr_seq = []
    for t in range(seq_len):
        attrs_at_t = []
        for b in edge_attr_seq_batch:
            attr = b[t]
            if attr.numel() > 0:
                attrs_at_t.append(attr)
            else:
                # 如果属性为空，创建一个具有正确维度的空张量
                attrs_at_t.append(torch.empty(0, config.EDGE_ATTR_DIM, dtype=torch.float))
        edge_attr_seq.append(tuple(attrs_at_t))

    collated = {
        'input_features': input_features,
        'target_features': target_features,
        'edge_index_seq': edge_index_seq,
        'edge_attr_seq': edge_attr_seq,
        'node_mask': node_mask,
        'input_node_mask': torch.stack(input_node_masks),
        'target_node_mask': torch.stack(target_node_masks),
        'target_horizon_mask': torch.stack(target_horizon_masks)
    }

    if include_baseline:
        collated['baseline_input_features'] = torch.stack(baseline_input_padded)
        collated['baseline_target_features'] = torch.stack(baseline_target_padded)

    return collated
