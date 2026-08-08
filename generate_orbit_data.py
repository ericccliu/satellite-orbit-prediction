"""
轨道数据生成工具
基于 visualize_orbit.py 的数据获取逻辑，批量生成卫星轨道训练数据

功能：
1. 从 Celestrak 获取 TLE 数据
2. 转换为 ECI 坐标序列（含 SGP4 基线）
3. 生成图结构（边连接关系）
4. 导出为训练就绪的数据集
"""

import argparse
import asyncio
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional
import json

from data_acquisition import CelestrakClient, TLEParser
from data_preprocessing import DataPreprocessor
from graph_construction import SatelliteGraphBuilder
from config import logger, config


class OrbitDataGenerator:
    """轨道数据生成器"""
    
    def __init__(
        self,
        graph_strategy: str = 'hybrid',
        max_distance: float = None,
        time_step_hours: float = None,
        total_hours: float = None
    ):
        """
        初始化生成器
        
        Args:
            graph_strategy: 图构建策略 ('orbital_plane', 'distance', 'knn', 'hybrid', 'multiscale')
            max_distance: 边连接最大距离（km，用于 distance 策略）
            time_step_hours: 时间步长（小时）
            total_hours: 总时长（小时）
        """
        # 可选覆盖全局配置
        if time_step_hours is not None:
            config.TIME_STEP_HOURS = time_step_hours
            logger.info(f"⏱️  时间步长: {time_step_hours} 小时")
        
        if total_hours is not None:
            config.TOTAL_HOURS = total_hours
            logger.info(f"⏱️  总时长: {total_hours} 小时")
        
        self.graph_builder = SatelliteGraphBuilder(
            strategy=graph_strategy,
            max_distance=max_distance or config.MAX_DISTANCE
        )
        
        self.client = CelestrakClient()
        
        logger.info(f"🛠️  数据生成器初始化完成")
        logger.info(f"  图策略: {graph_strategy}")
        logger.info(f"  时间步: {config.TIME_STEP_HOURS}h × {int(config.TOTAL_HOURS / config.TIME_STEP_HOURS)} = {config.TOTAL_HOURS}h")
    
    async def fetch_tle_data(
        self,
        groups: List[str],
        max_satellites: Optional[int] = None
    ) -> dict:
        """
        异步获取 TLE 数据
        
        Args:
            groups: Celestrak 卫星组列表
            max_satellites: 每组最大卫星数量限制
        
        Returns:
            TLE 字典 {sat_id: [line1, line2]}
        """
        logger.info(f"📡 开始获取 TLE 数据: {', '.join(groups)}")
        
        all_tle = {}
        for group in groups:
            try:
                logger.info(f"  正在获取 {group}...")
                tle_str = await self.client.fetch_tle_by_group(group)
                tle_dict = TLEParser.parse_tle_string(tle_str)
                
                # 限制数量
                if max_satellites and len(tle_dict) > max_satellites:
                    import random
                    sat_ids = random.sample(list(tle_dict.keys()), max_satellites)
                    tle_dict = {sid: tle_dict[sid] for sid in sat_ids}
                    logger.info(f"  ✅ {group}: {len(tle_dict)} 颗（已限制）")
                else:
                    logger.info(f"  ✅ {group}: {len(tle_dict)} 颗")
                
                all_tle.update(tle_dict)
            
            except Exception as e:
                logger.error(f"  ❌ {group} 获取失败: {e}")
        
        logger.info(f"📊 总计获取: {len(all_tle)} 颗卫星")
        return all_tle
    
    def generate_eci_sequences(self, tle_data: dict) -> pd.DataFrame:
        """
        生成 ECI 坐标序列（含 SGP4 基线）
        
        Args:
            tle_data: TLE 字典
        
        Returns:
            卫星数据 DataFrame（包含 positions, velocities, sgp4_positions, sgp4_velocities）
        """
        logger.info(f"🔄 正在生成 ECI 轨道序列...")
        satellites_df = DataPreprocessor.tle_to_eci_sequence(tle_data)
        
        if satellites_df.empty:
            logger.error("❌ 未能生成任何轨道数据")
            return satellites_df
        
        logger.info(f"✅ 成功生成 {len(satellites_df)} 颗卫星的轨道序列")
        
        # 数据质量检查
        logger.info(f"📊 数据质量报告:")
        for col in ['positions', 'velocities']:
            if col in satellites_df.columns:
                sample = satellites_df[col].iloc[0]
                if isinstance(sample, (list, np.ndarray)):
                    sample = np.array(sample)
                    logger.info(f"  {col}: 形状 {sample.shape}, 范围 [{sample.min():.3f}, {sample.max():.3f}]")
        
        return satellites_df
    
    def build_graph_edges(self, satellites_df: pd.DataFrame, time_idx: int = 0) -> tuple:
        """
        构建图结构边关系
        
        Args:
            satellites_df: 卫星数据
            time_idx: 时间索引（用于提取当前时刻的位置）
        
        Returns:
            (edge_index, edge_attr) 边索引和边属性
        """
        logger.info(f"🕸️  正在构建图结构（策略: {self.graph_builder.strategy_name}）...")
        
        edge_index, edge_attr = self.graph_builder.build_graph_edges(
            satellites_df,
            timestep=time_idx
        )
        
        logger.info(f"✅ 图结构生成完成: {edge_index.shape[1]} 条边")
        return edge_index, edge_attr
    
    def export_dataset(
        self,
        satellites_df: pd.DataFrame,
        output_file: str,
        format: str = 'feather',
        include_graph_sample: bool = True
    ):
        """
        导出数据集
        
        Args:
            satellites_df: 卫星数据
            output_file: 输出文件路径
            format: 输出格式 ('feather', 'json', 'csv', 'parquet')
            include_graph_sample: 是否包含图结构样本
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"💾 正在导出数据集: {output_file}")
        
        # 序列化数组列（Feather/Parquet 需要）
        export_df = satellites_df.copy()
        
        # 转换时间戳（Skyfield Time 对象 → ISO 字符串）
        if 'timestamps' in export_df.columns:
            export_df['timestamps'] = export_df['timestamps'].apply(
                lambda ts_list: [
                    t.utc_iso(places=6) if hasattr(t, 'utc_iso') else str(t)
                    for t in ts_list
                ]
            )
        
        for col in ['positions', 'velocities', 'sgp4_positions', 'sgp4_velocities']:
            if col in export_df.columns:
                export_df[col] = export_df[col].apply(
                    lambda x: x.tolist() if isinstance(x, np.ndarray) else x
                )
        
        # 导出主数据
        if format == 'feather':
            export_df.reset_index().to_feather(output_file)
        elif format == 'parquet':
            export_df.reset_index().to_parquet(output_file)
        elif format == 'json':
            export_df.reset_index().to_json(output_file, orient='records', indent=2)
        elif format == 'csv':
            # CSV 需要将数组列转为 JSON 字符串
            for col in ['positions', 'velocities', 'sgp4_positions', 'sgp4_velocities']:
                if col in export_df.columns:
                    export_df[col] = export_df[col].apply(json.dumps)
            export_df.reset_index().to_csv(output_file, index=False)
        else:
            raise ValueError(f"不支持的格式: {format}")
        
        logger.info(f"✅ 主数据集已导出: {output_file}")
        
        # 导出图结构样本（可选）
        if include_graph_sample:
            try:
                edge_index, edge_attr = self.build_graph_edges(satellites_df, time_idx=0)
                graph_file = output_path.with_name(output_path.stem + '_graph_sample.npz')
                np.savez(
                    graph_file,
                    edge_index=edge_index.cpu().numpy() if hasattr(edge_index, 'cpu') else edge_index,
                    edge_attr=edge_attr.cpu().numpy() if hasattr(edge_attr, 'cpu') else edge_attr
                )
                logger.info(f"📊 图结构样本已导出: {graph_file}")
            except Exception as e:
                logger.warning(f"⚠️  图结构导出失败: {e}")
        
        # 导出元数据
        metadata = {
            'total_satellites': len(satellites_df),
            'time_step_hours': config.TIME_STEP_HOURS,
            'total_hours': config.TOTAL_HOURS,
            'num_timesteps': int(config.TOTAL_HOURS / config.TIME_STEP_HOURS),
            'graph_strategy': self.graph_builder.strategy_name,
            'data_columns': list(satellites_df.columns),
            'residual_learning': config.RESIDUAL_LEARNING,
            'scale_position': config.SCALE.POSITION_SCALE,
            'scale_velocity': config.SCALE.VELOCITY_SCALE,
        }
        
        metadata_file = output_path.with_name(output_path.stem + '_metadata.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"📝 元数据已导出: {metadata_file}")
    
    async def generate(
        self,
        groups: List[str],
        output_file: str,
        max_satellites: Optional[int] = None,
        format: str = 'feather',
        include_graph: bool = True
    ):
        """
        完整生成流程
        
        Args:
            groups: 卫星组列表
            output_file: 输出文件路径
            max_satellites: 最大卫星数量
            format: 输出格式
            include_graph: 是否包含图样本
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"🚀 开始生成轨道数据集")
        logger.info(f"{'='*80}\n")
        
        # 1. 获取 TLE 数据
        tle_data = await self.fetch_tle_data(groups, max_satellites)
        
        if not tle_data:
            logger.error("❌ 未获取到任何 TLE 数据")
            return
        
        # 2. 生成 ECI 序列
        satellites_df = self.generate_eci_sequences(tle_data)
        
        if satellites_df.empty:
            logger.error("❌ 轨道序列生成失败")
            return
        
        # 3. 导出数据集
        self.export_dataset(
            satellites_df,
            output_file,
            format=format,
            include_graph_sample=include_graph
        )
        
        logger.info(f"\n{'='*80}")
        logger.info(f"✅ 数据集生成完成！")
        logger.info(f"{'='*80}\n")
        
        # 打印使用示例
        logger.info(f"📚 数据集使用示例:")
        logger.info(f"  import pandas as pd")
        if format == 'feather':
            logger.info(f"  df = pd.read_feather('{output_file}')")
        elif format == 'parquet':
            logger.info(f"  df = pd.read_parquet('{output_file}')")
        elif format == 'json':
            logger.info(f"  df = pd.read_json('{output_file}', orient='records')")
        elif format == 'csv':
            logger.info(f"  df = pd.read_csv('{output_file}')")
        logger.info(f"  df.set_index('satellite_id', inplace=True)")


async def main():
    parser = argparse.ArgumentParser(
        description="轨道数据生成工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 生成 Starlink 数据集（默认 Feather 格式）
  python generate_orbit_data.py --groups starlink --output data/starlink_train.feather
  
  # 生成混合星座数据集（限制数量）
  python generate_orbit_data.py --groups starlink oneweb --max-sats 100 --output data/mixed_100.parquet --format parquet
  
  # 生成高分辨率数据（小时间步）
  python generate_orbit_data.py --groups starlink --time-step 0.05 --total-hours 48 --output data/high_res.feather
  
  # 生成不同图策略的数据集
  python generate_orbit_data.py --groups oneweb --graph-strategy multiscale --output data/oneweb_multiscale.feather
        """
    )
    
    parser.add_argument(
        '--groups',
        nargs='+',
        required=True,
        help='Celestrak 卫星组（例如: starlink oneweb gps-ops）'
    )
    
    parser.add_argument(
        '--output',
        required=True,
        help='输出文件路径'
    )
    
    parser.add_argument(
        '--max-sats',
        type=int,
        default=None,
        help='每组最大卫星数量限制'
    )
    
    parser.add_argument(
        '--format',
        choices=['feather', 'parquet', 'json', 'csv'],
        default='feather',
        help='输出格式（默认: feather）'
    )
    
    parser.add_argument(
        '--graph-strategy',
        choices=['orbital_plane', 'distance', 'knn', 'hybrid', 'multiscale'],
        default='hybrid',
        help='图构建策略（默认: hybrid）'
    )
    
    parser.add_argument(
        '--max-distance',
        type=float,
        default=None,
        help='边连接最大距离（km，用于 distance 策略）'
    )
    
    parser.add_argument(
        '--time-step',
        type=float,
        default=None,
        help='时间步长（小时，默认使用 config.TIME_STEP_HOURS）'
    )
    
    parser.add_argument(
        '--total-hours',
        type=float,
        default=None,
        help='总时长（小时，默认使用 config.TOTAL_HOURS）'
    )
    
    parser.add_argument(
        '--no-graph',
        action='store_true',
        help='不导出图结构样本'
    )
    
    args = parser.parse_args()
    
    # 创建生成器
    generator = OrbitDataGenerator(
        graph_strategy=args.graph_strategy,
        max_distance=args.max_distance,
        time_step_hours=args.time_step,
        total_hours=args.total_hours
    )
    
    # 执行生成
    await generator.generate(
        groups=args.groups,
        output_file=args.output,
        max_satellites=args.max_sats,
        format=args.format,
        include_graph=(not args.no_graph)
    )


if __name__ == '__main__':
    asyncio.run(main())
