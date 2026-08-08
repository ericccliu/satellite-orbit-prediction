"""
学生模型星座整体预测脚本

功能：
1. 使用训练好的轻量级学生模型，批量预测整个星座的所有卫星轨道。
2. 直接加载 PyTorch Geometric 图数据进行全图推理。
3. 输出格式与教师模型预测脚本兼容（Parquet, CSV, JSON）。
4. 统计预测指标和性能。
"""

import argparse
from collections.abc import Mapping
import math
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime
import time
import asyncio
from tqdm import tqdm
import json
import os
import warnings
from numbers import Integral

from config import config, logger
from student_model import LightweightStudentSTGNN
from graph_construction import SatelliteGraphBuilder
from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor
from torch_geometric.data import Data
from dataset import SatelliteDataset, collate_fn


_MODEL_CONFIG_FIELDS = ('input_dim', 'seq_len', 'pred_len', 'hidden_dim')
_SCALE_FIELDS = ('position_scale_km', 'velocity_scale_km_s')


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"Student checkpoint has invalid {name}={value!r}; expected a positive integer")
    return int(value)


def _positive_scale(value, name: str) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Student checkpoint has invalid {name}") from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Student checkpoint {name} must be positive and finite")
    return scale


def _validate_state_scales(scales, *, source: str) -> dict[str, float]:
    if not isinstance(scales, Mapping):
        raise ValueError(f"{source} must be a mapping with position and velocity scales")
    return {
        key: _positive_scale(scales.get(key), f"{source}.{key}")
        for key in _SCALE_FIELDS
    }


def _validate_metadata_checkpoint(payload: Mapping) -> dict:
    """Validate the architecture and unit contract persisted by train_student.py."""
    version = _positive_int(payload.get('checkpoint_version'), 'checkpoint_version')
    state_dict = payload.get('model_state_dict')
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("Student metadata checkpoint must contain a non-empty model_state_dict mapping")

    raw_model_config = payload.get('model_config')
    if not isinstance(raw_model_config, Mapping):
        raise ValueError("Student metadata checkpoint is missing a model_config mapping")
    model_config = {
        key: _positive_int(raw_model_config.get(key), f"model_config.{key}")
        for key in _MODEL_CONFIG_FIELDS
    }

    representation = payload.get('training_representation')
    if representation not in {'normalized', 'absolute'}:
        raise ValueError(
            "Student metadata checkpoint must explicitly declare "
            "training_representation as 'normalized' or 'absolute'"
        )

    scales_key = 'state_scales' if 'state_scales' in payload else 'scales'
    if scales_key not in payload:
        raise ValueError("Student metadata checkpoint is missing state_scales/scales; refusing to guess units")
    state_scales = _validate_state_scales(payload[scales_key], source=scales_key)

    contract_key = 'data_contract' if 'data_contract' in payload else 'contract'
    if contract_key not in payload or not isinstance(payload[contract_key], Mapping):
        raise ValueError("Student metadata checkpoint is missing a usable data_contract/contract mapping")
    data_contract = dict(payload[contract_key])

    sequence = data_contract.get('sequence')
    if not isinstance(sequence, Mapping):
        raise ValueError("Student checkpoint data contract is missing a sequence mapping")
    for key in ('seq_len', 'pred_len'):
        contract_value = _positive_int(sequence.get(key), f"data_contract.sequence.{key}")
        if contract_value != model_config[key]:
            raise ValueError(
                f"Student checkpoint {key} disagrees between model_config={model_config[key]} "
                f"and data_contract.sequence={contract_value}"
            )

    normalization = data_contract.get('normalization')
    if not isinstance(normalization, Mapping):
        raise ValueError("Student checkpoint data contract is missing a normalization mapping")
    if not isinstance(normalization.get('storage_normalized'), bool):
        raise ValueError("Student checkpoint data contract must declare normalization.storage_normalized")
    contract_scales = _validate_state_scales(
        normalization,
        source='data_contract.normalization',
    )
    for key in _SCALE_FIELDS:
        if not math.isclose(state_scales[key], contract_scales[key], rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"Student checkpoint {key} disagrees between {scales_key} and data_contract.normalization"
            )

    if data_contract.get('state_units') != {'position': 'km', 'velocity': 'km/s'}:
        raise ValueError("Student checkpoint data contract must use position=km and velocity=km/s")
    if data_contract.get('state_representation') not in {'absolute', 'normalized'}:
        raise ValueError("Student checkpoint data contract has an unsupported state_representation")

    return {
        'legacy': False,
        'checkpoint_version': version,
        'model_state_dict': state_dict,
        'model_config': model_config,
        'training_representation': representation,
        'state_scales': state_scales,
        'data_contract': data_contract,
        'payload': dict(payload),
    }


def load_student_checkpoint(model_path: str | Path, *, map_location='cpu') -> dict:
    """Load either a contract-bearing student checkpoint or a legacy raw state dict.

    A raw state dict has no reliable architecture or unit metadata. It remains
    loadable for deployment compatibility, but callers must explicitly supply
    an output representation and, for normalized output, both state scales.
    """
    path = Path(model_path)
    payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, Mapping):
        raise ValueError("Student checkpoint must be a state_dict mapping or metadata wrapper mapping")

    if 'model_state_dict' in payload:
        return _validate_metadata_checkpoint(payload)

    metadata_markers = {
        'checkpoint_version', 'model_config', 'training_representation',
        'state_scales', 'scales', 'data_contract', 'contract',
    }
    if metadata_markers.intersection(payload):
        raise ValueError("Student checkpoint appears to be metadata-wrapped but lacks model_state_dict")
    if not payload:
        raise ValueError("Legacy student checkpoint state_dict is empty")

    warning = (
        f"Legacy raw student checkpoint {path} has no architecture, representation, or state-scale "
        "contract. No scales will be inferred; inference must explicitly declare its legacy contract."
    )
    warnings.warn(warning, RuntimeWarning, stacklevel=2)
    logger.warning(warning)
    return {
        'legacy': True,
        'model_state_dict': payload,
        'model_config': None,
        'training_representation': None,
        'state_scales': None,
        'data_contract': None,
        'payload': payload,
    }


def resolve_student_output_contract(
    checkpoint: Mapping,
    *,
    legacy_representation: str | None = None,
    legacy_position_scale_km: float | None = None,
    legacy_velocity_scale_km_s: float | None = None,
) -> tuple[str, dict[str, float] | None]:
    """Return the output units contract without ever falling back to config scales."""
    if not checkpoint['legacy']:
        return checkpoint['training_representation'], checkpoint['state_scales']

    if legacy_representation not in {'absolute', 'normalized'}:
        raise ValueError(
            "Legacy raw student checkpoint has no output representation. Pass "
            "--legacy-representation absolute or normalized; refusing to guess."
        )
    if legacy_representation == 'absolute':
        return 'absolute', None

    if legacy_position_scale_km is None or legacy_velocity_scale_km_s is None:
        raise ValueError(
            "Legacy normalized student checkpoint requires both --legacy-position-scale-km "
            "and --legacy-velocity-scale-km-s; refusing to guess scales."
        )
    return 'normalized', {
        'position_scale_km': _positive_scale(
            legacy_position_scale_km, 'legacy_position_scale_km'
        ),
        'velocity_scale_km_s': _positive_scale(
            legacy_velocity_scale_km_s, 'legacy_velocity_scale_km_s'
        ),
    }


def build_student_model_from_checkpoint(
    checkpoint: Mapping,
    *,
    input_dim: int,
    seq_len: int,
    pred_len: int,
    default_hidden_dim: int,
    device: torch.device,
) -> LightweightStudentSTGNN:
    """Instantiate and strictly load a student model against its saved architecture contract."""
    runtime_config = {
        'input_dim': _positive_int(input_dim, 'runtime input_dim'),
        'seq_len': _positive_int(seq_len, 'runtime seq_len'),
        'pred_len': _positive_int(pred_len, 'runtime pred_len'),
    }
    if checkpoint['legacy']:
        model_config = {**runtime_config, 'hidden_dim': _positive_int(default_hidden_dim, 'default_hidden_dim')}
        logger.warning(
            "Loading legacy raw student state_dict against explicit runtime architecture %s; "
            "the checkpoint itself cannot verify this architecture.",
            model_config,
        )
    else:
        model_config = checkpoint['model_config']
        mismatches = {
            key: (model_config[key], runtime_config[key])
            for key in runtime_config
            if model_config[key] != runtime_config[key]
        }
        if mismatches:
            detail = ', '.join(
                f"{key}: checkpoint={saved}, runtime={runtime}"
                for key, (saved, runtime) in mismatches.items()
            )
            raise ValueError(f"Student checkpoint architecture conflicts with runtime data ({detail})")

    model = LightweightStudentSTGNN(**model_config).to(device)
    try:
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    except RuntimeError as exc:
        raise ValueError("Student checkpoint weights are incompatible with its resolved architecture") from exc
    return model

class StudentPredictor:
    """学生模型整体预测器"""

    def __init__(
        self,
        model_path: str,
        device: str = 'cuda',
        *,
        legacy_representation: str | None = None,
        legacy_position_scale_km: float | None = None,
        legacy_velocity_scale_km_s: float | None = None,
    ):
        self.model_path = model_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self._checkpoint = None
        self._output_representation = None
        self._state_scales = None
        self._legacy_representation = legacy_representation
        self._legacy_position_scale_km = legacy_position_scale_km
        self._legacy_velocity_scale_km_s = legacy_velocity_scale_km_s
        logger.info(f"✅ 学生模型预测器初始化: 设备 {self.device}")

    def read_checkpoint(self) -> dict:
        """Read and validate checkpoint metadata before preparing runtime data."""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        self._checkpoint = load_student_checkpoint(self.model_path, map_location='cpu')
        return self._checkpoint

    def load_model(
        self,
        input_dim: int,
        seq_len: int,
        pred_len: int,
        *,
        checkpoint: Mapping | None = None,
    ):
        """加载学生模型"""
        logger.info(f"🧠 正在加载学生模型: {self.model_path}")
        checkpoint = checkpoint or self._checkpoint or self.read_checkpoint()
        self._output_representation, self._state_scales = resolve_student_output_contract(
            checkpoint,
            legacy_representation=self._legacy_representation,
            legacy_position_scale_km=self._legacy_position_scale_km,
            legacy_velocity_scale_km_s=self._legacy_velocity_scale_km_s,
        )
        self.model = build_student_model_from_checkpoint(
            checkpoint,
            input_dim=input_dim,
            seq_len=seq_len,
            pred_len=pred_len,
            default_hidden_dim=config.STUDENT_HIDDEN_DIM,
            device=self.device,
        )
        self.model.eval()
        logger.info("✅ 学生模型加载成功")

    def prepare_constellation_graph(
        self,
        groups: list[str],
        max_satellites: int | None = None,
        *,
        seq_len: int | None = None,
        pred_len: int | None = None,
    ) -> tuple[Data, pd.DataFrame]:
        """准备星座的完整图数据"""
        seq_len = _positive_int(config.SEQ_LEN if seq_len is None else seq_len, 'seq_len')
        pred_len = _positive_int(config.PRED_LEN if pred_len is None else pred_len, 'pred_len')
        logger.info(f"🛰️  开始获取并处理星座数据: {groups}")
        client = CelestrakClient()
        tle_dict_all = {}
        for group in groups:
            try:
                tle_str = asyncio.run(client.fetch_tle_by_group(group, max_satellites=max_satellites))
                if tle_str:
                    tle_dict = TLEParser.parse_tle_string(tle_str)
                    tle_dict_all.update(tle_dict)
                    logger.info(f"✅ {group}: 获取 {len(tle_dict)} 颗卫星")
            except Exception as e:
                logger.error(f"❌ {group}: 获取失败 - {e}")

        if not tle_dict_all:
            raise RuntimeError("未能获取任何卫星数据")

        logger.info(f"📊 总计获取 {len(tle_dict_all)} 颗卫星，正在转换为ECI轨道序列...")
        satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_dict_all)
        logger.info("✅ ECI轨道序列生成完成")

        logger.info("🕸️  正在构建全星座图...")
        graph_builder = SatelliteGraphBuilder(strategy=config.GRAPH_STRATEGY)
        
        # 通过 SatelliteDataset 和 collate_fn 构造全图数据
        dataset = SatelliteDataset(
            satellites_df=satellites_df,
            graph_builder=graph_builder,
            seq_len=seq_len,
            pred_len=pred_len,
            force_absolute=True  # 学生模型是绝对模式
        )
        
        # 手动将整个数据集收集到一个批次中
        if len(dataset) == 0:
            raise ValueError("未能从 TLE 数据创建任何有效的数据点")
        
        batch_dict = collate_fn([dataset[0]])
        
        # 从批次字典中提取学生模型所需的数据
        # input_features: [B, N, L, F], B=1 -> [N, L, F]
        raw_features = batch_dict["input_features"].squeeze(0)
        
        # 学生模型只接受基础的 6 维状态向量 [x, y, z, vx, vy, vz]
        # 假设前 6 维是状态向量 (这取决于 DataPreprocessor 的实现，通常是前 6 维)
        # 如果 input_features 包含更多特征（如空间天气），我们需要截取
        if raw_features.shape[-1] > 6:
            x_history_S_N_F = raw_features[..., :6]
        else:
            x_history_S_N_F = raw_features
        
        # [FIX] 维度换位：[S, N, F] -> [N, S, F]，以匹配学生模型期望的输入格式
        x_history = x_history_S_N_F.permute(1, 0, 2)
            
        # 确保数据类型为 float32
        x_history = x_history.float()

        # 学生模型使用静态图，取第一个时间步的图结构
        # edge_index_seq is List[Tuple[Tensor]]
        edge_index = batch_dict["edge_index_seq"][0][0]

        # 创建 PyG Data 对象
        full_graph = Data(
            x_history=x_history,
            edge_index=edge_index,
            num_nodes=x_history.shape[0]
        )

        # 添加评估和ID映射所需的数据
        positions = torch.tensor(np.array(satellites_df['positions'].tolist()), dtype=torch.float32)
        velocities = torch.tensor(np.array(satellites_df['velocities'].tolist()), dtype=torch.float32)
        state_vectors = torch.cat([positions, velocities], dim=-1)
        full_graph.y_actual = state_vectors[:, seq_len:seq_len + pred_len, :]
        full_graph.satellite_ids = list(satellites_df.index)

        logger.info("✅ 全星座图构建完成")
        return full_graph, satellites_df

    def predict_constellation(
        self,
        groups: list[str],
        max_satellites: int | None = None,
        output_file: str | None = None,
        output_format: str = 'parquet'
    ):
        """执行星座整体预测"""
        logger.info("🚀 开始学生模型星座整体预测")
        start_time = time.time()

        checkpoint = self.read_checkpoint()
        if checkpoint['legacy']:
            checkpoint_seq_len = config.SEQ_LEN
            checkpoint_pred_len = config.PRED_LEN
        else:
            checkpoint_seq_len = checkpoint['model_config']['seq_len']
            checkpoint_pred_len = checkpoint['model_config']['pred_len']
        full_graph, satellites_df = self.prepare_constellation_graph(
            groups,
            max_satellites,
            seq_len=checkpoint_seq_len,
            pred_len=checkpoint_pred_len,
        )

        # 加载模型
        self.load_model(
            input_dim=full_graph.x_history.size(-1),
            seq_len=checkpoint_seq_len,
            pred_len=checkpoint_pred_len,
            checkpoint=checkpoint,
        )
        
        # 执行预测
        predict_start = time.time()
        with torch.no_grad():
            graph_on_device = full_graph.to(self.device)
            predictions_tensor = self.model(graph_on_device)
        
        # 将结果移回CPU并处理
        predictions_tensor = predictions_tensor.cpu()
        logger.info(
            "学生模型输出(%s)统计: mean=%.4f std=%.4f min=%.4f max=%.4f",
            self._output_representation,
            predictions_tensor.mean().item(),
            predictions_tensor.std().item(),
            predictions_tensor.min().item(),
            predictions_tensor.max().item(),
        )
        
        # The student model output contract is [N, checkpoint pred_len, 6].
        num_nodes = full_graph.num_nodes
        pred_len = self.model.pred_len
        if predictions_tensor.shape != (num_nodes, pred_len, 6):
            raise RuntimeError(
                "Student model output violates its checkpoint architecture contract: "
                f"got={tuple(predictions_tensor.shape)}, expected={(num_nodes, pred_len, 6)}"
            )
        predictions_reshaped = predictions_tensor
        
        predict_time = time.time() - predict_start
        logger.info(f"⏱️  模型推理耗时: {predict_time:.2f} 秒")
        
        # 构建结果字典
        all_predictions = {}
        for i, sat_id in enumerate(full_graph.satellite_ids):
            all_predictions[sat_id] = predictions_reshaped[i].numpy()
            
        # 构建并保存DataFrame
        results_df = self._build_results_dataframe(all_predictions, satellites_df, pred_len)
        
        if output_file:
            # (复用 predict_constellation.py 中的保存和统计逻辑)
            self._save_results(results_df, output_file, output_format)
        
        total_time = time.time() - start_time
        self._print_statistics(results_df, total_time)

        return results_df

    def _build_results_dataframe(self, predictions, satellites_df, prediction_horizon):
        if self._output_representation not in {'normalized', 'absolute'}:
            raise RuntimeError("Student output representation was not established by checkpoint loading")
        records = []
        for sat_id, trajectory in predictions.items():
            positions = trajectory[:, :3]
            velocities = trajectory[:, 3:6]

            # Restore units only from the checkpoint (or an explicit legacy contract).
            if self._output_representation == 'normalized':
                if self._state_scales is None:
                    raise RuntimeError("Normalized student output has no verified state scales")
                pos_scale = self._state_scales['position_scale_km']
                vel_scale = self._state_scales['velocity_scale_km_s']
                positions = positions * pos_scale
                velocities = velocities * vel_scale
            
            # 真实轨道
            actual_pos = np.array(satellites_df.loc[sat_id]['positions'])
            start_idx = self.model.seq_len
            end_idx = start_idx + prediction_horizon
            true_positions = actual_pos[start_idx:end_idx]
            
            # 计算RMSE
            pos_errors = positions - true_positions
            pos_rmse = np.sqrt(np.mean(np.sum(pos_errors**2, axis=1)))
            
            records.append({
                'satellite_id': sat_id,
                'predicted_positions': positions.tolist(),
                'predicted_velocities': velocities.tolist(),
                'position_rmse_km': pos_rmse,
                'prediction_steps': prediction_horizon,
                'model_type': 'student'
            })
        return pd.DataFrame(records)

    def _save_results(self, results, output_file, output_format):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_format == 'parquet':
            results.to_parquet(output_path, index=False)
        elif output_format == 'csv':
            results_csv = results.copy()
            for col in ['predicted_positions', 'predicted_velocities']:
                results_csv[col] = results_csv[col].apply(json.dumps)
            results_csv.to_csv(output_path, index=False)
        logger.info(f"💾 预测结果已保存到: {output_path}")

    def _print_statistics(self, results, total_time):
        logger.info("\n" + "="*80)
        logger.info("📊 学生模型星座预测统计")
        logger.info("="*80)
        total_sats = len(results)
        logger.info(f"  总卫星数: {total_sats}")
        logger.info(f"  总耗时: {total_time:.2f} 秒")
        if total_sats > 0:
            logger.info(f"  平均耗时: {total_time/total_sats:.4f} 秒/颗")
            logger.info(f"\n  位置预测精度:")
            logger.info(f"    平均 RMSE: {results['position_rmse_km'].mean():.3f} km")
            logger.info(f"    中位数 RMSE: {results['position_rmse_km'].median():.3f} km")
        logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description="使用学生模型进行星座整体预测")
    parser.add_argument('--groups', nargs='+', required=True, help='Celestrak 星座组 (e.g., starlink)')
    parser.add_argument('--model-path', default=config.STUDENT_MODEL_PATH, help=f'学生模型路径 (默认: {config.STUDENT_MODEL_PATH})')
    parser.add_argument('--max-sats', type=int, help='限制卫星数 (用于测试)')
    parser.add_argument('--output', default='results/student_predictions.parquet', help='输出文件路径')
    parser.add_argument('--format', choices=['parquet', 'csv'], default='parquet', help='输出格式')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='计算设备')
    parser.add_argument(
        '--legacy-representation',
        choices=['absolute', 'normalized'],
        help='旧版 raw state_dict 的输出表示；旧 checkpoint 必填，避免猜测单位。',
    )
    parser.add_argument(
        '--legacy-position-scale-km',
        type=float,
        help='旧版 normalized checkpoint 的显式位置尺度（km）。',
    )
    parser.add_argument(
        '--legacy-velocity-scale-km-s',
        type=float,
        help='旧版 normalized checkpoint 的显式速度尺度（km/s）。',
    )
    args = parser.parse_args()

    predictor = StudentPredictor(
        model_path=args.model_path,
        device=args.device,
        legacy_representation=args.legacy_representation,
        legacy_position_scale_km=args.legacy_position_scale_km,
        legacy_velocity_scale_km_s=args.legacy_velocity_scale_km_s,
    )
    predictor.predict_constellation(
        groups=args.groups,
        max_satellites=args.max_sats,
        output_file=args.output,
        output_format=args.format
    )

if __name__ == '__main__':
    main()
