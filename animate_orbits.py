"""
轨道动画生成工具
基于生成的轨道数据创建动态可视化

功能：
1. 从 Feather/Parquet/CSV 加载轨道数据
2. 生成 3D 轨道动画（HTML/MP4/GIF）
3. 支持多卫星同步演示
4. 可选显示轨迹历史、预测误差、速度矢量等
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

from config import logger, config


class OrbitAnimator:
    """轨道动画生成器"""
    
    def __init__(
        self,
        data_file: str,
        satellite_ids: Optional[List[str]] = None,
        max_satellites: Optional[int] = None
    ):
        """
        初始化动画生成器
        
        Args:
            data_file: 数据文件路径 (.feather/.parquet/.csv/.json)
            satellite_ids: 指定卫星 ID 列表
            max_satellites: 最大卫星数量（随机采样）
        """
        self.data_file = Path(data_file)
        self.satellite_ids = satellite_ids
        self.max_satellites = max_satellites
        
        self.satellites_df = None
        self.metadata = None
        
        self._load_data()
        self._filter_satellites()
    
    def _load_data(self):
        """加载轨道数据"""
        logger.info(f"📂 加载轨道数据: {self.data_file}")
        
        if not self.data_file.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.data_file}")
        
        # 加载主数据
        if self.data_file.suffix == '.feather':
            self.satellites_df = pd.read_feather(self.data_file)
        elif self.data_file.suffix == '.parquet':
            self.satellites_df = pd.read_parquet(self.data_file)
        elif self.data_file.suffix == '.csv':
            self.satellites_df = pd.read_csv(self.data_file)
            # 反序列化 JSON 列
            for col in ['positions', 'velocities', 'sgp4_positions', 'sgp4_velocities', 'timestamps']:
                if col in self.satellites_df.columns:
                    self.satellites_df[col] = self.satellites_df[col].apply(
                        lambda x: json.loads(x) if pd.notna(x) and isinstance(x, str) else x
                    )
        elif self.data_file.suffix == '.json':
            self.satellites_df = pd.read_json(self.data_file, orient='records')
        else:
            raise ValueError(f"不支持的文件格式: {self.data_file.suffix}")
        
        if 'satellite_id' in self.satellites_df.columns:
            self.satellites_df.set_index('satellite_id', inplace=True)
        
        logger.info(f"✅ 成功加载 {len(self.satellites_df)} 颗卫星的数据")
        
        # 加载元数据（可选）
        metadata_file = self.data_file.with_name(self.data_file.stem + '_metadata.json')
        if metadata_file.exists():
            with open(metadata_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            logger.info(f"📋 元数据: {self.metadata.get('num_timesteps', 'N/A')} 时间步, "
                       f"{self.metadata.get('time_step_hours', 'N/A')} 小时/步")
    
    def _filter_satellites(self):
        """筛选卫星"""
        if self.satellite_ids:
            valid_ids = set(self.satellite_ids) & set(self.satellites_df.index)
            self.satellites_df = self.satellites_df.loc[list(valid_ids)]
            logger.info(f"🎯 筛选指定卫星: {len(self.satellites_df)} 颗")
        
        elif self.max_satellites and len(self.satellites_df) > self.max_satellites:
            import random
            sample_ids = random.sample(list(self.satellites_df.index), self.max_satellites)
            self.satellites_df = self.satellites_df.loc[sample_ids]
            logger.info(f"🎲 随机采样: {len(self.satellites_df)} 颗")
    
    def create_animation(
        self,
        output_file: str = 'orbit_animation.html',
        fps: int = 10,
        show_trail: bool = True,
        trail_length: int = 10,
        show_earth: bool = True,
        show_velocity: bool = False,
        show_sgp4_baseline: bool = False,
        speed_multiplier: float = 1.0,
        camera_mode: str = 'auto'
    ):
        """
        生成轨道动画
        
        Args:
            output_file: 输出文件路径
            fps: 帧率（帧/秒）
            show_trail: 显示轨迹历史
            trail_length: 轨迹长度（时间步）
            show_earth: 显示地球
            show_velocity: 显示速度矢量
            show_sgp4_baseline: 显示 SGP4 基线对比
            speed_multiplier: 播放速度倍数
            camera_mode: 相机模式 ('auto', 'follow', 'fixed')
        """
        logger.info(f"🎬 开始生成动画...")
        logger.info(f"  卫星数量: {len(self.satellites_df)}")
        logger.info(f"  帧率: {fps} fps")
        logger.info(f"  播放速度: {speed_multiplier}x")
        
        # 提取轨道数据
        orbit_data = self._prepare_orbit_data()
        num_timesteps = orbit_data['num_timesteps']
        
        logger.info(f"  总时间步: {num_timesteps}")
        
        # 创建动画帧
        frames = []
        for t in range(0, num_timesteps, max(1, int(1 / speed_multiplier))):
            frame = self._create_frame(
                orbit_data,
                t,
                show_trail,
                trail_length,
                show_velocity,
                show_sgp4_baseline
            )
            frames.append(frame)
        
        logger.info(f"  生成帧数: {len(frames)}")
        
        # 创建初始图形
        fig = self._create_figure(
            orbit_data,
            frames,
            show_earth,
            camera_mode
        )
        
        # 配置动画控制
        fig.update_layout(
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': '▶️ 播放',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 1000 / fps, 'redraw': True},
                            'fromcurrent': True,
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    },
                    {
                        'label': '⏸️ 暂停',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    }
                ],
                'x': 0.1,
                'xanchor': 'left',
                'y': 1.15,
                'yanchor': 'top'
            }],
            sliders=[{
                'active': 0,
                'steps': [
                    {
                        'args': [[f.name], {
                            'frame': {'duration': 0, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }],
                        'label': f'{i}',
                        'method': 'animate'
                    }
                    for i, f in enumerate(frames)
                ],
                'x': 0.1,
                'len': 0.9,
                'xanchor': 'left',
                'y': 0,
                'yanchor': 'top',
                'pad': {'b': 10, 't': 50},
                'currentvalue': {
                    'visible': True,
                    'prefix': '时间步: ',
                    'xanchor': 'right',
                    'font': {'size': 14}
                }
            }]
        )
        
        # 保存动画
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fig.write_html(output_file)
        logger.info(f"✅ 动画已保存: {output_file}")
        
        # 打印统计信息
        if self.metadata:
            total_hours = num_timesteps * self.metadata.get('time_step_hours', 1.0)
            logger.info(f"📊 动画统计:")
            logger.info(f"  时间跨度: {total_hours:.1f} 小时")
            logger.info(f"  动画时长: {len(frames) / fps:.1f} 秒（{fps} fps）")
    
    def _prepare_orbit_data(self) -> Dict:
        """准备轨道数据"""
        orbit_data = {
            'satellite_ids': list(self.satellites_df.index),
            'positions': {},
            'velocities': {},
            'sgp4_positions': {},
            'num_timesteps': 0
        }
        
        for sat_id, row in self.satellites_df.iterrows():
            # 确保数据是正确的 NumPy 数组格式
            positions = np.array(row['positions'])
            # 处理嵌套列表情况（从 JSON/CSV 加载时可能出现）
            if positions.dtype == object:
                positions = np.array([np.array(p) if isinstance(p, (list, np.ndarray)) else p for p in positions])
            orbit_data['positions'][sat_id] = positions
            orbit_data['num_timesteps'] = max(orbit_data['num_timesteps'], len(positions))
            
            # 修正 NaN/None 判断逻辑
            if 'velocities' in row and row['velocities'] is not None:
                velocities = np.array(row['velocities'])
                # 如果全是 NaN，则跳过（兼容对象数组）
                try:
                    all_nan = pd.isna(velocities).all()
                except Exception:
                    all_nan = False
                if not all_nan:
                    if velocities.dtype == object:
                        velocities = np.array([np.array(v) if isinstance(v, (list, np.ndarray)) else v for v in velocities])
                    orbit_data['velocities'][sat_id] = velocities

            if 'sgp4_positions' in row and row['sgp4_positions'] is not None:
                sgp4_pos = np.array(row['sgp4_positions'])
                try:
                    all_nan = pd.isna(sgp4_pos).all()
                except Exception:
                    all_nan = False
                if not all_nan:
                    if sgp4_pos.dtype == object:
                        sgp4_pos = np.array([np.array(p) if isinstance(p, (list, np.ndarray)) else p for p in sgp4_pos])
                    orbit_data['sgp4_positions'][sat_id] = sgp4_pos
        
        return orbit_data
    
    def _create_frame(
        self,
        orbit_data: Dict,
        timestep: int,
        show_trail: bool,
        trail_length: int,
        show_velocity: bool,
        show_sgp4: bool
    ) -> go.Frame:
        """创建单帧"""
        traces = []
        
        for sat_id in orbit_data['satellite_ids']:
            positions = orbit_data['positions'][sat_id]
            
            if timestep >= len(positions):
                continue
            
            current_pos = np.array(positions[timestep])
            
            # 验证数组形状
            if current_pos.ndim != 1 or len(current_pos) != 3:
                logger.warning(f"⚠️  {sat_id} 时间步 {timestep} 位置数据格式异常: {current_pos.shape}")
                continue
            
            # 当前位置（点）
            traces.append(go.Scatter3d(
                x=[float(current_pos[0])],
                y=[float(current_pos[1])],
                z=[float(current_pos[2])],
                mode='markers',
                marker=dict(size=3, color='red'),
                name=sat_id,
                showlegend=False,
                hovertemplate=f'{sat_id}<br>x: %{{x:.1f}} km<br>y: %{{y:.1f}} km<br>z: %{{z:.1f}} km<extra></extra>'
            ))
            
            # 轨迹历史（线）
            if show_trail and timestep > 0:
                start_idx = max(0, timestep - trail_length)
                trail = np.array(positions[start_idx:timestep+1])
                
                # 确保轨迹是 (N, 3) 形状
                if trail.ndim == 2 and trail.shape[1] == 3:
                    traces.append(go.Scatter3d(
                        x=trail[:, 0],
                        y=trail[:, 1],
                        z=trail[:, 2],
                        mode='lines',
                        line=dict(width=2, color='rgba(100, 149, 237, 0.6)'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                else:
                    logger.warning(f"⚠️  {sat_id} 轨迹数据形状异常: {trail.shape}")
            
            # 速度矢量
            if show_velocity and sat_id in orbit_data['velocities']:
                velocities = orbit_data['velocities'][sat_id]
                if timestep < len(velocities):
                    vel = np.array(velocities[timestep])
                    if vel.ndim == 1 and len(vel) == 3:
                        # 速度矢量缩放（可视化）
                        vel_scale = 500
                        end_pos = current_pos + vel * vel_scale
                        traces.append(go.Scatter3d(
                            x=[float(current_pos[0]), float(end_pos[0])],
                            y=[float(current_pos[1]), float(end_pos[1])],
                            z=[float(current_pos[2]), float(end_pos[2])],
                            mode='lines',
                            line=dict(width=3, color='yellow'),
                            showlegend=False,
                            hoverinfo='skip'
                        ))
            
            # SGP4 基线对比
            if show_sgp4 and sat_id in orbit_data['sgp4_positions']:
                sgp4_pos = orbit_data['sgp4_positions'][sat_id]
                if timestep < len(sgp4_pos):
                    sgp4_current = np.array(sgp4_pos[timestep])
                    if sgp4_current.ndim == 1 and len(sgp4_current) == 3:
                        traces.append(go.Scatter3d(
                            x=[float(sgp4_current[0])],
                            y=[float(sgp4_current[1])],
                            z=[float(sgp4_current[2])],
                            mode='markers',
                            marker=dict(size=4, color='orange', symbol='diamond'),
                            name=f'{sat_id} (SGP4)',
                            showlegend=False,
                            hovertemplate=f'{sat_id} SGP4<br>x: %{{x:.1f}} km<extra></extra>'
                        ))
        
        return go.Frame(data=traces, name=f'frame_{timestep}')
    
    def _create_figure(
        self,
        orbit_data: Dict,
        frames: List[go.Frame],
        show_earth: bool,
        camera_mode: str
    ) -> go.Figure:
        """创建图形对象"""
        fig = go.Figure(frames=frames)
        
        # 添加地球
        if show_earth:
            u = np.linspace(0, 2 * np.pi, 50)
            v = np.linspace(0, np.pi, 50)
            x = 6371 * np.outer(np.cos(u), np.sin(v))
            y = 6371 * np.outer(np.sin(u), np.sin(v))
            z = 6371 * np.outer(np.ones(np.size(u)), np.cos(v))
            
            fig.add_trace(go.Surface(
                x=x, y=y, z=z,
                colorscale=[[0, '#0066ff'], [1, '#33cc33']],
                showscale=False,
                name='Earth',
                hoverinfo='skip'
            ))
        
        # 添加初始帧数据
        if frames:
            for trace in frames[0].data:
                fig.add_trace(trace)
        
        # 布局配置
        fig.update_layout(
            title=dict(
                text=f'卫星轨道动画 ({len(orbit_data["satellite_ids"])} 颗卫星)',
                x=0.5,
                xanchor='center'
            ),
            scene=dict(
                xaxis_title='ECI X (km)',
                yaxis_title='ECI Y (km)',
                zaxis_title='ECI Z (km)',
                aspectmode='data',
                camera=self._get_camera_config(camera_mode)
            ),
            height=700,
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        return fig
    
    def _get_camera_config(self, mode: str) -> dict:
        """获取相机配置"""
        configs = {
            'auto': dict(
                eye=dict(x=1.5, y=1.5, z=1.2),
                center=dict(x=0, y=0, z=0)
            ),
            'follow': dict(
                eye=dict(x=2.0, y=0, z=0.5),
                center=dict(x=0, y=0, z=0)
            ),
            'fixed': dict(
                eye=dict(x=0, y=0, z=2.5),
                center=dict(x=0, y=0, z=0)
            )
        }
        return configs.get(mode, configs['auto'])
    
    def create_comparison_animation(
        self,
        prediction_file: str,
        output_file: str = 'comparison_animation.html',
        fps: int = 10
    ):
        """
        创建真实轨道与预测轨道对比动画
        
        Args:
            prediction_file: 预测结果文件（来自 predict_constellation.py）
            output_file: 输出文件
            fps: 帧率
        """
        logger.info(f"🎬 生成对比动画...")
        
        # 加载预测数据
        if prediction_file.endswith('.parquet'):
            pred_df = pd.read_parquet(prediction_file)
        elif prediction_file.endswith('.csv'):
            pred_df = pd.read_csv(prediction_file)
            for col in ['predicted_positions', 'timestamps']:
                if col in pred_df.columns:
                    pred_df[col] = pred_df[col].apply(json.loads)
        else:
            raise ValueError(f"不支持的预测文件格式: {prediction_file}")
        
        pred_df.set_index('satellite_id', inplace=True)
        
        # 找到共同卫星
        common_ids = set(self.satellites_df.index) & set(pred_df.index)
        logger.info(f"  共同卫星: {len(common_ids)} 颗")
        
        if not common_ids:
            logger.error("❌ 没有共同卫星，无法生成对比动画")
            return
        
        # TODO: 实现对比动画生成逻辑
        logger.warning("⚠️  对比动画功能尚在开发中")


def main():
    parser = argparse.ArgumentParser(
        description="轨道动画生成工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基础动画（自动采样 10 颗卫星）
  python animate_orbits.py data/starlink_72h.feather --max-sats 10 --output animations/starlink_10.html
  
  # 高帧率动画（含轨迹历史）
  python animate_orbits.py data/starlink_72h.feather --max-sats 5 --fps 20 --trail-length 20 --output animations/high_fps.html
  
  # 显示速度矢量和 SGP4 基线
  python animate_orbits.py data/starlink_72h.feather --satellite-ids STARLINK-1209 STARLINK-1234 --show-velocity --show-sgp4 --output animations/detailed.html
  
  # 快速播放模式
  python animate_orbits.py data/starlink_72h.feather --max-sats 20 --speed 3.0 --fps 15 --output animations/fast.html
        """
    )
    
    parser.add_argument(
        'data_file',
        help='轨道数据文件路径 (.feather/.parquet/.csv/.json)'
    )
    
    parser.add_argument(
        '--satellite-ids',
        nargs='+',
        help='指定卫星 ID（多个）'
    )
    
    parser.add_argument(
        '--max-sats',
        type=int,
        default=None,
        help='最大卫星数量（随机采样）'
    )
    
    parser.add_argument(
        '--output',
        default='orbit_animation.html',
        help='输出文件路径（默认: orbit_animation.html）'
    )
    
    parser.add_argument(
        '--fps',
        type=int,
        default=10,
        help='帧率（帧/秒，默认: 10）'
    )
    
    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='播放速度倍数（默认: 1.0）'
    )
    
    parser.add_argument(
        '--trail-length',
        type=int,
        default=10,
        help='轨迹历史长度（时间步，默认: 10）'
    )
    
    parser.add_argument(
        '--no-trail',
        action='store_true',
        help='不显示轨迹历史'
    )
    
    parser.add_argument(
        '--no-earth',
        action='store_true',
        help='不显示地球'
    )
    
    parser.add_argument(
        '--show-velocity',
        action='store_true',
        help='显示速度矢量'
    )
    
    parser.add_argument(
        '--show-sgp4',
        action='store_true',
        help='显示 SGP4 基线对比'
    )
    
    parser.add_argument(
        '--camera',
        choices=['auto', 'follow', 'fixed'],
        default='auto',
        help='相机模式（默认: auto）'
    )
    
    parser.add_argument(
        '--compare',
        help='预测结果文件路径（生成对比动画）'
    )
    
    args = parser.parse_args()
    
    # 创建动画生成器
    animator = OrbitAnimator(
        data_file=args.data_file,
        satellite_ids=args.satellite_ids,
        max_satellites=args.max_sats
    )
    
    # 生成动画
    if args.compare:
        animator.create_comparison_animation(
            prediction_file=args.compare,
            output_file=args.output,
            fps=args.fps
        )
    else:
        animator.create_animation(
            output_file=args.output,
            fps=args.fps,
            show_trail=(not args.no_trail),
            trail_length=args.trail_length,
            show_earth=(not args.no_earth),
            show_velocity=args.show_velocity,
            show_sgp4_baseline=args.show_sgp4,
            speed_multiplier=args.speed,
            camera_mode=args.camera
        )


if __name__ == '__main__':
    main()
