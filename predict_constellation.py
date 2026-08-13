"""
星座整体级别轨道预测脚本

功能：
1. 批量预测整个星座的所有卫星轨道
2. 支持多种输出格式（Parquet, CSV, JSON）
3. 统计预测指标和性能分析
4. 支持分批处理大规模星座
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import json
from tqdm import tqdm
import time
import asyncio
import torch

from config import config, logger
from prediction_service import SatellitePredictionService
from graph_construction import SatelliteGraphBuilder
from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor


class ConstellationPredictor:
    """星座整体预测器"""
    
    def __init__(
        self,
        model_type: str = 'residual',
        model_path: Optional[str] = None,
        batch_size: int = 100,
        device: Optional[str] = None
    ):
        """
        初始化预测器
        
        Args:
            model_type: 模型类型 ('residual', 'absolute', 'residual_simplified', 'absolute_simplified')
            model_path: 自定义模型路径（可选）
            batch_size: 批处理大小
            device: 计算设备；None 时自动选择 CUDA/CPU
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size 必须是正整数")
        self.model_type = model_type
        self.batch_size = batch_size
        self.device = device
        
        # 确定模型路径
        if model_path:
            self.model_paths = [model_path]
        else:
            model_file = f"best_model_{model_type}.pth"
            self.model_paths = [str(Path("models") / model_file)]
        
        # 确定是否为绝对模式
        self.force_absolute = "absolute" in model_type.lower()
        
        # 初始化图构建器
        self.graph_builder = SatelliteGraphBuilder(
            strategy=config.GRAPH_STRATEGY,
            max_distance=config.MAX_DISTANCE
        )
        
        self.service = None
        logger.info(f"✅ 预测器初始化: {model_type} 模式，批大小 {batch_size}")
    
    def load_constellation_data(
        self,
        groups: List[str],
        max_satellites: Optional[int] = None,
        tle_file: Optional[str] = None,
        total_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        加载星座TLE数据并转换为ECI序列
        
        Args:
            groups: Celestrak卫星组列表 (如 ['starlink', 'oneweb'])
            max_satellites: 限制卫星数量（用于测试）
        
        Returns:
            包含ECI轨道数据的DataFrame
        """
        logger.info(
            "🛰️  开始加载星座数据: %s",
            f"local TLE {tle_file}" if tle_file else groups,
        )
        
        # 同步获取TLE数据
        tle_dict_all = {}
        if tle_file:
            tle_path = Path(tle_file)
            if not tle_path.is_file():
                raise FileNotFoundError(f"本地 TLE 文件不存在: {tle_path}")
            tle_dict_all.update(TLEParser.parse_tle_string(tle_path.read_text(encoding='utf-8')))
        else:
            client = CelestrakClient()
            for group in groups:
                try:
                    logger.info(f"获取 {group} 组 TLE 数据 (超时: {CelestrakClient.TIMEOUT_CONFIG.get(group, 30)}s, 限制: {max_satellites or '无'})")
                    tle_str = asyncio.run(client.fetch_tle_by_group(group, max_satellites=max_satellites))
                    if tle_str:
                        tle_dict = TLEParser.parse_tle_string(tle_str)
                        tle_dict_all.update(tle_dict)
                        logger.info(f"✅ {group}: 获取 {len(tle_dict)} 颗卫星")
                    else:
                        logger.warning(f"⚠️  {group}: 未获取到数据")
                except Exception as e:
                    logger.error(f"❌ {group}: 获取失败 - {e}")
        
        if not tle_dict_all:
            raise RuntimeError("未能获取任何卫星数据")
        
        checkpoint_path = Path(self.model_paths[0])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"模型检查点不存在: {checkpoint_path}")
        checkpoint_state = torch.load(checkpoint_path, map_location='cpu')
        data_contract = SatellitePredictionService._extract_data_contract(checkpoint_state) or {}
        step_hours = float(data_contract.get('time_step_hours', config.TIME_STEP_HOURS))
        seq_len = int(data_contract.get('seq_len', config.SEQ_LEN))
        pred_len = int(data_contract.get('pred_len', config.PRED_LEN))
        required_hours = (seq_len + pred_len + 1) * step_hours
        if total_hours is not None and float(total_hours) < required_hours:
            raise ValueError(
                f"--total-hours={total_hours} is shorter than the checkpoint window "
                f"requirement {required_hours:.6g} h"
            )

        original_use_hpop = bool(config.USE_HPOP_LABELS)
        original_step = float(config.TIME_STEP_HOURS)
        original_total = float(config.TOTAL_HOURS)
        try:
            # Online forecasting has no future numerical truth. Build only the
            # SGP4 states allowed by the checkpoint's causal input contract.
            config.USE_HPOP_LABELS = False
            config.TIME_STEP_HOURS = step_hours
            config.TOTAL_HOURS = float(total_hours) if total_hours is not None else required_hours
            logger.info(f"📊 总计加载 {len(tle_dict_all)} 颗卫星，正在生成 SGP4 输入序列...")
            satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_dict_all)
        finally:
            config.USE_HPOP_LABELS = original_use_hpop
            config.TIME_STEP_HOURS = original_step
            config.TOTAL_HOURS = original_total
        if satellites_df is None or satellites_df.empty:
            raise RuntimeError("TLE 数据未生成任何可预测卫星；拒绝加载空星座")
        logger.info(f"✅ ECI轨道序列生成完成: {len(satellites_df)} 颗卫星")
        
        # 初始化预测服务
        self.service = SatellitePredictionService(
            model_paths=self.model_paths,
            graph_builder=self.graph_builder,
            force_absolute=self.force_absolute,
            device=self.device
        )
        
        # 设置卫星数据（会触发模型加载）
        self.service.satellite_db = satellites_df
        
        return satellites_df

    def _checkpoint_prediction_horizon(self) -> int:
        """Return the loaded checkpoint's fixed output horizon without falling back to config."""
        if self.service is None:
            raise RuntimeError("请先调用 load_constellation_data 加载数据和 checkpoint")
        horizon = getattr(self.service, "_model_pred_len", None)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise RuntimeError("已加载 checkpoint 未声明有效的固定 pred_len")
        return horizon

    def _checkpoint_sequence_length(self) -> int:
        """Return the loaded checkpoint's input sequence length without using config."""
        if self.service is None:
            raise RuntimeError("请先调用 load_constellation_data 加载数据和 checkpoint")
        sequence_length = getattr(self.service, "_model_seq_len", None)
        if (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or sequence_length <= 0
        ):
            raise RuntimeError("已加载 checkpoint 未声明有效的固定 seq_len")
        return sequence_length

    def _checkpoint_time_step_hours(self) -> float:
        """Return the loaded checkpoint cadence, falling back only for legacy checkpoints."""
        if self.service is None:
            raise RuntimeError("请先调用 load_constellation_data 加载数据和 checkpoint")
        data_contract = getattr(self.service, '_data_contract', None)
        raw_step = (
            data_contract.get('time_step_hours')
            if isinstance(data_contract, dict)
            else None
        )
        step_hours = float(config.TIME_STEP_HOURS if raw_step is None else raw_step)
        if not np.isfinite(step_hours) or step_hours <= 0:
            raise RuntimeError("已加载 checkpoint 未声明有效的 time_step_hours")
        return step_hours

    def _resolve_prediction_horizon(self, prediction_horizon: Optional[int]) -> int:
        """Validate a CLI request against the loaded checkpoint contract."""
        checkpoint_horizon = self._checkpoint_prediction_horizon()
        if prediction_horizon is None:
            return checkpoint_horizon
        if isinstance(prediction_horizon, bool) or not isinstance(prediction_horizon, int):
            raise ValueError("--horizon 必须是正整数")
        if prediction_horizon <= 0:
            raise ValueError("--horizon 必须大于 0")
        if prediction_horizon > checkpoint_horizon:
            raise ValueError(
                "--horizon 超过已加载 checkpoint 的固定 pred_len: "
                f"requested={prediction_horizon}, checkpoint_pred_len={checkpoint_horizon}。"
                "请使用不超过 checkpoint 长度的值；CLI 不会静默截断或自动外推。"
            )
        return prediction_horizon
    
    def predict_batch(
        self,
        satellite_ids: List[str],
        prediction_horizon: int = None
    ) -> Dict[str, np.ndarray]:
        """
        批量预测一组卫星的轨道
        
        Args:
            satellite_ids: 卫星ID列表
            prediction_horizon: 预测时间步长（默认使用已加载 checkpoint 的 pred_len）
        
        Returns:
            {satellite_id: trajectory_array} 字典
        """
        prediction_horizon = self._resolve_prediction_horizon(prediction_horizon)
        
        # 调用预测服务（服务层已完成残差->绝对轨道恢复，如有需要会叠加基线）
        predictions = self.service.predict_orbits(
            satellite_ids=satellite_ids,
            prediction_horizon=prediction_horizon
        )

        results = {}
        for sat_id, data in predictions.items():
            trajectory = np.array(data['mean_trajectory'], dtype=np.float32)  # [T, 6]
            results[sat_id] = trajectory
        
        return results
    
    def predict_constellation(
        self,
        groups: List[str],
        prediction_horizon: int = None,
        max_satellites: Optional[int] = None,
        output_file: Optional[str] = None,
        output_format: str = 'parquet',
        tle_file: Optional[str] = None,
        total_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        预测整个星座的轨道
        
        Args:
            groups: 星座组列表
            prediction_horizon: 预测时长（时间步）
            max_satellites: 限制卫星数量
            output_file: 输出文件路径
            output_format: 输出格式 ('parquet', 'csv', 'json')
        
        Returns:
            包含预测结果的DataFrame
        """
        logger.info(f"🚀 开始星座整体预测")
        logger.info(f"   星座组: {groups}")
        logger.info(f"   模型类型: {self.model_type}")
        logger.info(f"   批处理大小: {self.batch_size}")
        
        # 加载数据
        start_time = time.time()
        load_options = {}
        if tle_file is not None:
            load_options['tle_file'] = tle_file
        if total_hours is not None:
            load_options['total_hours'] = total_hours
        satellites_df = self.load_constellation_data(
            groups, max_satellites, **load_options
        )
        if satellites_df is None or satellites_df.empty:
            raise RuntimeError("星座数据为空；拒绝执行预测或写入空结果文件")
        prediction_horizon = self._resolve_prediction_horizon(prediction_horizon)
        time_step_hours = self._checkpoint_time_step_hours()
        load_time = time.time() - start_time
        logger.info(f"⏱️  数据加载耗时: {load_time:.2f} 秒")
        logger.info(
            "   预测步长: %d 步 (%.3f 小时，checkpoint 步长 %.6g 小时)",
            prediction_horizon,
            prediction_horizon * time_step_hours,
            time_step_hours,
        )
        
        # 分批预测
        satellite_ids = list(satellites_df.index)
        total_satellites = len(satellite_ids)
        if total_satellites == 0:
            raise RuntimeError("星座数据未包含可预测卫星；拒绝写入空结果文件")
        num_batches = (total_satellites + self.batch_size - 1) // self.batch_size
        
        logger.info(f"📊 共 {total_satellites} 颗卫星，分 {num_batches} 批处理")
        
        all_predictions = {}
        predict_start = time.time()
        
        for i in tqdm(range(num_batches), desc="预测进度"):
            batch_start = i * self.batch_size
            batch_end = min((i + 1) * self.batch_size, total_satellites)
            batch_ids = satellite_ids[batch_start:batch_end]
            
            try:
                batch_predictions = self.predict_batch(batch_ids, prediction_horizon)
                all_predictions.update(batch_predictions)
            except (ValueError, RuntimeError):
                # Input and checkpoint-contract failures must reach the CLI unchanged.
                raise
            except Exception as e:
                logger.error(f"❌ 批次 {i+1}/{num_batches} 预测失败: {e}")
                # 继续处理其他批次
                continue

        if not all_predictions:
            raise RuntimeError("没有生成任何有效预测；拒绝写入空结果文件")
        
        predict_time = time.time() - predict_start
        logger.info(f"⏱️  预测计算耗时: {predict_time:.2f} 秒")
        logger.info(f"   平均每颗卫星: {predict_time / total_satellites:.3f} 秒")
        
        # 构建结果DataFrame
        results = self._build_results_dataframe(
            all_predictions,
            satellites_df,
            prediction_horizon
        )
        if results.empty:
            raise RuntimeError("预测结果为空；拒绝写入空结果文件")
        
        # 保存结果
        if output_file:
            self._save_results(results, output_file, output_format)
        
        # 统计信息
        self._print_statistics(results, load_time + predict_time)
        
        return results
    
    @staticmethod
    def _rms_3d(errors: np.ndarray) -> float:
        """Match training's sqrt(mean(sum(error_vector ** 2))) metric."""
        errors = np.asarray(errors, dtype=np.float64)
        if errors.ndim != 2 or errors.shape[0] == 0 or errors.shape[1] != 3:
            return float("nan")
        return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))

    def _build_results_dataframe(
        self,
        predictions: Dict[str, np.ndarray],
        satellites_df: pd.DataFrame,
        prediction_horizon: int
    ) -> pd.DataFrame:
        """Build result rows without altering a model trajectory's shape or semantics."""
        columns = [
            'satellite_id', 'predicted_positions', 'predicted_velocities', 'timestamps',
            'rms_3d_position_km', 'rms_3d_velocity_km_s',
            # Retain the previous names for readers of older result files.
            'position_rmse_km', 'velocity_rmse_km_s',
            'prediction_steps', 'model_type', 'reference_source'
        ]
        records = []
        start_idx = self._checkpoint_sequence_length()

        for sat_id, raw_trajectory in predictions.items():
            try:
                trajectory = np.asarray(raw_trajectory, dtype=np.float32)
                if trajectory.ndim != 2 or trajectory.shape[0] != prediction_horizon:
                    logger.warning(
                        "⚠️  %s 轨迹长度或维度不符合请求合同: got=%s, requested_horizon=%s",
                        sat_id,
                        trajectory.shape,
                        prediction_horizon,
                    )
                    continue

                if trajectory.shape[1] == 6:
                    positions = trajectory[:, :3]
                    velocities = trajectory[:, 3:6]
                elif trajectory.shape[1] == 3:
                    positions = trajectory
                    velocities = None
                else:
                    logger.warning(f"⚠️  {sat_id} 轨迹特征维度不受支持: {trajectory.shape}")
                    continue

                position_rms = np.nan
                velocity_rms = np.nan
                pred_timestamps = None
                reference_source = None

                if sat_id in satellites_df.index:
                    satellite_data = satellites_df.loc[sat_id]
                    reference_source = str(satellite_data.get('label_source', 'unknown'))
                    actual_pos = np.asarray(satellite_data['positions'], dtype=np.float32)
                    if actual_pos.ndim != 2 or actual_pos.shape[1] != 3:
                        raise ValueError(f"真实位置应为 [T, 3]，实际为 {actual_pos.shape}")

                    actual_vel = None
                    if velocities is not None:
                        actual_vel = np.asarray(satellite_data['velocities'], dtype=np.float32)
                        if actual_vel.ndim != 2 or actual_vel.shape[1] != 3:
                            raise ValueError(f"真实速度应为 [T, 3]，实际为 {actual_vel.shape}")

                    end_idx = start_idx + prediction_horizon
                    if end_idx <= actual_pos.shape[0]:
                        true_positions = actual_pos[start_idx:end_idx]
                        position_rms = self._rms_3d(positions - true_positions)

                        if velocities is not None and end_idx <= actual_vel.shape[0]:
                            true_velocities = actual_vel[start_idx:end_idx]
                            velocity_rms = self._rms_3d(velocities - true_velocities)

                        timestamps = satellite_data.get('timestamps')
                        if timestamps is not None:
                            candidate_timestamps = timestamps[start_idx:end_idx]
                            if len(candidate_timestamps) == prediction_horizon:
                                try:
                                    if hasattr(candidate_timestamps[0], 'utc_iso'):
                                        pred_timestamps = [
                                            t.utc_iso(places=6) for t in candidate_timestamps
                                        ]
                                    elif hasattr(candidate_timestamps[0], 'isoformat'):
                                        pred_timestamps = [
                                            t.isoformat() if hasattr(t, 'isoformat') else str(t)
                                            for t in candidate_timestamps
                                        ]
                                    else:
                                        pred_timestamps = [str(t) for t in candidate_timestamps]
                                except (IndexError, TypeError, ValueError):
                                    pred_timestamps = None

                records.append({
                    'satellite_id': sat_id,
                    'predicted_positions': positions.tolist(),
                    'predicted_velocities': None if velocities is None else velocities.tolist(),
                    'timestamps': pred_timestamps,
                    'rms_3d_position_km': position_rms,
                    'rms_3d_velocity_km_s': velocity_rms,
                    'position_rmse_km': position_rms,
                    'velocity_rmse_km_s': velocity_rms,
                    'prediction_steps': prediction_horizon,
                    'model_type': self.model_type,
                    'reference_source': reference_source,
                })
            except Exception as e:
                logger.warning(f"⚠️  构建 {sat_id} 结果时出错: {e}")

        if not records:
            logger.warning("⚠️  没有成功构建任何预测结果")
            return pd.DataFrame(columns=columns)

        return pd.DataFrame(records, columns=columns)
    
    def _save_results(
        self,
        results: pd.DataFrame,
        output_file: str,
        output_format: str
    ):
        """保存预测结果"""
        if results is None or results.empty:
            raise ValueError("预测结果为空；拒绝写入空结果文件")

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_format == 'parquet':
            results.to_parquet(output_path, index=False)
        elif output_format == 'csv':
            # CSV需要序列化列表列
            results_csv = results.copy()
            for col in ['predicted_positions', 'predicted_velocities', 'timestamps']:
                if col in results_csv.columns:
                    results_csv[col] = results_csv[col].apply(json.dumps)
            results_csv.to_csv(output_path, index=False)
        elif output_format == 'json':
            results.to_json(output_path, orient='records', indent=2)
        else:
            raise ValueError(f"不支持的输出格式: {output_format}")
        
        logger.info(f"💾 预测结果已保存到: {output_path}")
    
    def _print_statistics(self, results: pd.DataFrame, total_time: float):
        """打印统计信息"""
        logger.info("\n" + "=" * 80)
        logger.info("📊 星座预测统计")
        logger.info("=" * 80)
        total_sats = len(results)

        position_metric = (
            'rms_3d_position_km'
            if 'rms_3d_position_km' in results.columns
            else 'position_rmse_km' if 'position_rmse_km' in results.columns else None
        )
        velocity_metric = (
            'rms_3d_velocity_km_s'
            if 'rms_3d_velocity_km_s' in results.columns
            else 'velocity_rmse_km_s' if 'velocity_rmse_km_s' in results.columns else None
        )
        if position_metric is None:
            logger.warning("⚠️  结果中缺少 rms_3d_position_km 指标，无法计算精度统计")
            logger.info(f"  总卫星数: {total_sats}")
            logger.info(f"  总耗时: {total_time:.2f} 秒")
            logger.info(f"  平均耗时: {total_time/total_sats:.3f} 秒/颗" if total_sats > 0 else "  平均耗时: N/A")
            logger.info("=" * 80)
            return

        position_values = pd.to_numeric(results[position_metric], errors='coerce').to_numpy(dtype=float)
        position_values = position_values[np.isfinite(position_values)]
        logger.info(f"  总卫星数: {total_sats}")
        if 'reference_source' in results.columns:
            sources = sorted(set(results['reference_source'].dropna().astype(str)))
            logger.info("  误差参考源: %s", ', '.join(sources) if sources else 'unknown')
        logger.info(
            f"  可评估预测: {len(position_values)} ({len(position_values)/total_sats*100:.1f}%)"
            if total_sats > 0 else "  可评估预测: 0"
        )
        logger.info(f"  总耗时: {total_time:.2f} 秒")
        logger.info(f"  平均耗时: {total_time/total_sats:.3f} 秒/颗" if total_sats > 0 else "  平均耗时: N/A")

        if len(position_values) > 0:
            # Each output row has the same checked horizon, so this is the same
            # sqrt(global SSE / valid 3-D state-vector count) definition as training.
            global_position_rms = float(np.sqrt(np.mean(np.square(position_values))))
            logger.info(f"\n  位置 RMS（相对上述参考，{position_metric}）:")
            logger.info(f"    全局 RMS 3D: {global_position_rms:.3f} km")
            logger.info(f"    中位数 RMS 3D: {np.median(position_values):.3f} km")
            logger.info(f"    最小 RMS 3D: {np.min(position_values):.3f} km")
            logger.info(f"    最大 RMS 3D: {np.max(position_values):.3f} km")

            if velocity_metric is not None:
                velocity_values = pd.to_numeric(results[velocity_metric], errors='coerce').to_numpy(dtype=float)
                velocity_values = velocity_values[np.isfinite(velocity_values)]
                if len(velocity_values) > 0:
                    global_velocity_rms = float(np.sqrt(np.mean(np.square(velocity_values))))
                    logger.info(f"\n  速度 RMS（相对上述参考，{velocity_metric}）:")
                    logger.info(f"    全局 RMS 3D: {global_velocity_rms:.6f} km/s")
                    logger.info(f"    中位数 RMS 3D: {np.median(velocity_values):.6f} km/s")
        else:
            logger.warning("⚠️  所有预测结果的 rms_3d_position_km 均为 NaN，无法计算精度统计")

        logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="星座整体级别轨道预测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 预测 Starlink 星座（前100颗卫星测试）
  python predict_constellation.py --groups starlink --max-sats 100 --output results/starlink_pred.parquet
  
  # 预测完整 OneWeb 星座
  python predict_constellation.py --groups oneweb --model absolute --batch-size 200
  
  # 预测多个星座
  python predict_constellation.py --groups starlink oneweb --horizon 48 --output results/multi_constellation.parquet
  
  # 使用自定义模型
  python predict_constellation.py --groups starlink --model-path models/custom_model.pth --output results/custom_pred.csv --format csv
        """
    )
    
    parser.add_argument(
        '--groups',
        nargs='+',
        default=['starlink'],
        help='Celestrak 星座组列表 (如 starlink oneweb)'
    )
    parser.add_argument('--tle-file', help='本地 TLE 文件；提供后不访问网络')
    parser.add_argument('--total-hours', type=float, default=None, help='生成输入/基线序列的总时长（小时）')
    
    parser.add_argument(
        '--model',
        choices=['residual', 'absolute', 'residual_simplified', 'absolute_simplified'],
        default='residual',
        help='模型类型（默认: residual）'
    )
    
    parser.add_argument(
        '--model-path',
        help='自定义模型路径（覆盖 --model）'
    )
    
    parser.add_argument(
        '--horizon',
        type=int,
        default=None,
        help='预测时间步长（默认: 已加载 checkpoint 的 pred_len；不得超过该值）'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=100,
        help='批处理大小（默认: 100）'
    )
    
    parser.add_argument(
        '--max-sats',
        type=int,
        default=None,
        help='限制卫星数量（用于测试）'
    )
    
    parser.add_argument(
        '--output',
        default='results/constellation_predictions.parquet',
        help='输出文件路径（默认: results/constellation_predictions.parquet）'
    )
    
    parser.add_argument(
        '--format',
        choices=['parquet', 'csv', 'json'],
        default='parquet',
        help='输出格式（默认: parquet）'
    )
    
    parser.add_argument(
        '--device',
        choices=['auto', 'cuda', 'cpu'],
        default='auto',
        help='计算设备（默认: auto）'
    )
    
    args = parser.parse_args()
    
    # 创建预测器
    predictor = ConstellationPredictor(
        model_type=args.model,
        model_path=args.model_path,
        batch_size=args.batch_size,
        device=None if args.device == 'auto' else args.device
    )
    
    # 执行预测
    results = predictor.predict_constellation(
        groups=args.groups,
        prediction_horizon=args.horizon,
        max_satellites=args.max_sats,
        output_file=args.output,
        output_format=args.format,
        tle_file=args.tle_file,
        total_hours=args.total_hours,
    )
    
    logger.info(f"\n✅ 星座预测完成！共 {len(results)} 颗卫星")


if __name__ == '__main__':
    main()
