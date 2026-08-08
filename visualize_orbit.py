"""
轨道三维可视化模块（验证增强版）
支持真实轨道与预测轨道对比，包含误差分析、RMSE计算、多模型对比等验证功能
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, Optional, List, Tuple
import asyncio
import argparse
import pandas as pd
from pathlib import Path
from data_preprocessing import DataPreprocessor
from graph_construction import SatelliteGraphBuilder
from prediction_service import SatellitePredictionService
from config import config


def calculate_rmse(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """
    计算位置RMSE（整体、X/Y/Z分量、每个时间步）
    Args:
        actual: (N, 3) 真实位置
        predicted: (N, 3) 预测位置
    Returns:
        包含各项RMSE指标的字典
    """
    if actual.shape != predicted.shape:
        min_len = min(actual.shape[0], predicted.shape[0])
        actual = actual[:min_len]
        predicted = predicted[:min_len]
    
    errors = actual - predicted
    rmse_overall = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
    rmse_x = np.sqrt(np.mean(errors[:, 0]**2))
    rmse_y = np.sqrt(np.mean(errors[:, 1]**2))
    rmse_z = np.sqrt(np.mean(errors[:, 2]**2))
    rmse_per_step = np.sqrt(np.sum(errors**2, axis=1))
    
    return {
        'overall': rmse_overall,
        'x': rmse_x,
        'y': rmse_y,
        'z': rmse_z,
        'per_step': rmse_per_step,
        'mean_error': np.mean(errors, axis=0),
        'std_error': np.std(errors, axis=0)
    }


def print_validation_metrics(sat_id: str, metrics: Dict[str, float]):
    """打印验证指标"""
    print(f"\n📊 验证指标 - {sat_id}:")
    print(f"  总体 RMSE: {metrics['overall']:.3f} km")
    print(f"  X轴 RMSE: {metrics['x']:.3f} km")
    print(f"  Y轴 RMSE: {metrics['y']:.3f} km")
    print(f"  Z轴 RMSE: {metrics['z']:.3f} km")
    print(f"  平均误差: [{metrics['mean_error'][0]:.3f}, {metrics['mean_error'][1]:.3f}, {metrics['mean_error'][2]:.3f}] km")
    print(f"  误差标准差: [{metrics['std_error'][0]:.3f}, {metrics['std_error'][1]:.3f}, {metrics['std_error'][2]:.3f}] km")


def _resample_trajectory(traj: np.ndarray, target_len: int) -> np.ndarray:
    """对轨迹进行重采样以匹配目标长度"""
    if target_len <= 1 or traj.shape[0] >= target_len:
        return traj

    original_idx = np.linspace(0.0, 1.0, traj.shape[0])
    target_idx = np.linspace(0.0, 1.0, target_len)

    resampled = np.empty((target_len, traj.shape[1]), dtype=traj.dtype)
    for dim in range(traj.shape[1]):
        resampled[:, dim] = np.interp(target_idx, original_idx, traj[:, dim])

    return resampled


def plot_orbits(
    trajectories: Dict[str, np.ndarray],
    title: str = "Satellite Orbits",
    output_file: str = "orbit_visualization.html",
    predictions: Optional[Dict[str, np.ndarray]] = None,
    upsample_factor: int = 1,
    pred_line_style: str = "solid",
    pred_line_width: int = 3,
    fallback_markers: Optional[Dict[str, np.ndarray]] = None,
    show_error_plot: bool = True,
    export_metrics: bool = True,
):
    """
    使用 Plotly 可视化一个或多个卫星轨道，并展示误差分析。
    Args:
        trajectories: 字典，键是卫星ID，值是 (N, 3) 的Numpy数组，表示真实轨道（单位：km）。
        title: 图表标题。
        output_file: 输出的HTML文件名。
        predictions: 字典，键是卫星ID，值是 (M, 3) 的Numpy数组，表示预测轨道（单位：km）。
        show_error_plot: 是否显示误差时间序列图。
        export_metrics: 是否导出指标到CSV。
    """
    # 计算所有卫星的RMSE指标
    all_metrics = {}
    if predictions:
        for sat_id in predictions.keys():
            if sat_id in trajectories:
                actual = trajectories[sat_id]
                pred = predictions[sat_id]
                all_metrics[sat_id] = calculate_rmse(actual, pred)
                print_validation_metrics(sat_id, all_metrics[sat_id])
    
    # 创建子图布局：3D轨道 + 误差图
    if show_error_plot and predictions:
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.65, 0.35],
            specs=[[{'type': 'scatter3d'}], [{'type': 'scatter'}]],
            subplot_titles=(title, '预测误差随时间变化'),
            vertical_spacing=0.1
        )
    else:
        fig = go.Figure()

    # 1. 绘制地球（半径6371 km）
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = 6371 * np.outer(np.cos(u), np.sin(v))
    y = 6371 * np.outer(np.sin(u), np.sin(v))
    z = 6371 * np.outer(np.ones(np.size(u)), np.cos(v))
    earth_trace = go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, '#0066ff'], [1, '#33cc33']],
        showscale=False,
        name="Earth",
        hoverinfo='none'
    )
    if show_error_plot and predictions:
        fig.add_trace(earth_trace, row=1, col=1)
    else:
        fig.add_trace(earth_trace)

    # 2. 绘制真实轨道（可选加密插值，仅用于显示，不改变时间跨度）
    colors = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A',
              '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52']
    for i, (sat_id, traj) in enumerate(trajectories.items()):
        if traj.shape[1] != 3:
            print(f"⚠️  跳过 {sat_id}：真实轨迹形状应为 (N,3)，实际为 {traj.shape}")
            continue
        # 可视化插值：使曲线更平滑
        if isinstance(upsample_factor, int) and upsample_factor > 1:
            target_len = traj.shape[0] * upsample_factor
            traj_plot = _resample_trajectory(traj, target_len)
        else:
            traj_plot = traj
        color = colors[i % len(colors)]
        actual_trace = go.Scatter3d(
            x=traj_plot[:, 0], y=traj_plot[:, 1], z=traj_plot[:, 2],
            mode='lines',
            line=dict(color=color, width=4),
            name=f"{sat_id} (实际)",
            legendgroup=sat_id
        )
        if show_error_plot and predictions:
            fig.add_trace(actual_trace, row=1, col=1)
        else:
            fig.add_trace(actual_trace)

    # 3. 绘制预测轨道（即使没有对应真实轨道也绘制）+ 误差时间序列
    if predictions:
        pred_colors = ['#FF6F61', '#FF8C42', '#FFA500', '#FFB347', '#FFC87C']
        for idx, (sat_id, pred_traj) in enumerate(predictions.items()):
            if pred_traj.shape[1] != 3:
                print(f"⚠️  跳过 {sat_id} 预测：形状应为 (M,3)，实际为 {pred_traj.shape}")
                continue
            if np.isnan(pred_traj).any() or np.isinf(pred_traj).any():
                print(f"⚠️  跳过 {sat_id} 预测：包含 NaN 或 Inf")
                continue

            actual_traj = trajectories.get(sat_id)
            if actual_traj is not None and actual_traj.shape[0] > pred_traj.shape[0]:
                # 若展示的真实轨迹已被加密插值，则以"显示用长度"为准进行追平
                target_len = actual_traj.shape[0]
                pred_traj = _resample_trajectory(pred_traj, target_len)

            pred_color = pred_colors[idx % len(pred_colors)]
            line_kwargs = dict(color=pred_color, width=pred_line_width)
            if pred_line_style and pred_line_style != 'solid':
                line_kwargs['dash'] = pred_line_style
            pred_trace = go.Scatter3d(
                x=pred_traj[:, 0], y=pred_traj[:, 1], z=pred_traj[:, 2],
                mode='lines',
                line=line_kwargs,
                name=f"{sat_id} (预测)",
                legendgroup=sat_id
            )
            if show_error_plot:
                fig.add_trace(pred_trace, row=1, col=1)
            else:
                fig.add_trace(pred_trace)
            
            # 添加误差时间序列图
            if show_error_plot and sat_id in all_metrics:
                time_steps = np.arange(len(all_metrics[sat_id]['per_step'])) * config.TIME_STEP_HOURS
                error_trace = go.Scatter(
                    x=time_steps,
                    y=all_metrics[sat_id]['per_step'],
                    mode='lines+markers',
                    line=dict(color=pred_color, width=2),
                    marker=dict(size=4),
                    name=f"{sat_id}",
                    legendgroup=sat_id,
                    showlegend=False,
                    hovertemplate=f'{sat_id}<br>时间: %{{x:.2f}}h<br>RMSE: %{{y:.3f}} km<extra></extra>'
                )
                fig.add_trace(error_trace, row=2, col=1)

    # 3.1 标记回退点（如果有）
    if fallback_markers:
        for sat_id, pts in fallback_markers.items():
            if pts is None:
                continue
            pts = np.array(pts)
            if pts.size == 0 or pts.ndim != 2 or pts.shape[1] != 3:
                continue
            fallback_trace = go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode='markers',
                marker=dict(size=3, color='#FFA500', symbol='circle'),
                name=f"{sat_id} 回退点"
            )
            if show_error_plot and predictions:
                fig.add_trace(fallback_trace, row=1, col=1)
            else:
                fig.add_trace(fallback_trace)

    # 4. 布局设置
    if show_error_plot and predictions:
        fig.update_layout(
            height=900,
            showlegend=True,
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01),
            margin=dict(l=10, r=10, b=50, t=80)
        )
        fig.update_scenes(
            xaxis_title='ECI X (km)',
            yaxis_title='ECI Y (km)',
            zaxis_title='ECI Z (km)',
            aspectmode='data'
        )
        fig.update_xaxes(title_text="预测时间 (小时)", row=2, col=1)
        fig.update_yaxes(title_text="位置误差 RMSE (km)", row=2, col=1)
    else:
        fig.update_layout(
            title=dict(text=title, x=0.5),
            scene=dict(
                xaxis_title='ECI X (km)',
                yaxis_title='ECI Y (km)',
                zaxis_title='ECI Z (km)',
                aspectmode='data',
                annotations=[dict(
                    showarrow=False,
                    x=0, y=0, z=8000,
                    text="North Pole",
                    xanchor="left",
                    font=dict(color="white")
                )]
            ),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            margin=dict(l=0, r=0, b=0, t=40)
        )

    # 5. 保存可视化和指标
    fig.write_html(output_file)
    print(f"✅ 可视化图表已保存到: {output_file}")
    
    # 导出指标到CSV
    if export_metrics and all_metrics:
        metrics_file = Path(output_file).with_suffix('.csv')
        metrics_data = []
        for sat_id, metrics in all_metrics.items():
            metrics_data.append({
                'satellite_id': sat_id,
                'rmse_overall_km': metrics['overall'],
                'rmse_x_km': metrics['x'],
                'rmse_y_km': metrics['y'],
                'rmse_z_km': metrics['z'],
                'mean_error_x_km': metrics['mean_error'][0],
                'mean_error_y_km': metrics['mean_error'][1],
                'mean_error_z_km': metrics['mean_error'][2],
                'std_error_x_km': metrics['std_error'][0],
                'std_error_y_km': metrics['std_error'][1],
                'std_error_z_km': metrics['std_error'][2],
                'max_error_km': np.max(metrics['per_step']),
                'min_error_km': np.min(metrics['per_step'])
            })
        df_metrics = pd.DataFrame(metrics_data)
        df_metrics.to_csv(metrics_file, index=False)
        print(f"📊 验证指标已导出到: {metrics_file}")
        
        # 打印汇总统计
        print(f"\n📈 总体统计 ({len(all_metrics)} 颗卫星):")
        print(f"  平均 RMSE: {df_metrics['rmse_overall_km'].mean():.3f} ± {df_metrics['rmse_overall_km'].std():.3f} km")
        print(f"  最大 RMSE: {df_metrics['rmse_overall_km'].max():.3f} km ({df_metrics.loc[df_metrics['rmse_overall_km'].idxmax(), 'satellite_id']})")
        print(f"  最小 RMSE: {df_metrics['rmse_overall_km'].min():.3f} km ({df_metrics.loc[df_metrics['rmse_overall_km'].idxmin(), 'satellite_id']})")


async def main():
    parser = argparse.ArgumentParser(description="生成卫星轨道的三维可视化及模型验证。")
    parser.add_argument(
        "--satellite-ids",
        nargs="+",
        help="要可视化的一个或多个卫星ID (例如: STARLINK-1209)。与--batch-size互斥。"
    )
    parser.add_argument(
        "--group",
        type=str,
        default="STARLINK",
        help="卫星组名称 (例如: starlink, oneweb)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="orbit_visualization.html",
        help="输出HTML文件名"
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="是否绘制模型预测轨道"
    )
    parser.add_argument(
        "--prediction-horizon",
        type=int,
        default=config.DEFAULT_PREDICTION_HORIZON,
        help=f"模型预测步长 (默认: {config.DEFAULT_PREDICTION_HORIZON}, 最大: {config.MAX_PREDICTION_HORIZON})"
    )
    parser.add_argument(
        "--upsample-factor",
        type=int,
        default=1,
        help="仅用于可视化的轨迹加密插值倍数（不改变物理时间跨度）。例如 4 表示每段插值为4倍点数。"
    )
    # 同步策略：默认启用"短窗口对齐"，可用 --full-actual 切换为显示全时长真实轨道
    sync_group = parser.add_mutually_exclusive_group()
    sync_group.add_argument(
        "--short-window",
        dest="short_window",
        action="store_true",
        default=True,
        help="[默认] 仅对比短期预测窗口（从 SEQ_LEN 开始取与预测等长的真实片段），确保时间对齐。"
    )
    sync_group.add_argument(
        "--full-actual",
        dest="short_window",
        action="store_false",
        help="显示全时长真实轨道，并把预测插值追平显示长度（不改变预测的物理时间跨度）。"
    )
    parser.add_argument(
        "--total-hours",
        type=float,
        default=None,
        help="覆盖 config.TOTAL_HOURS（用于拉长真实轨道的时间范围）。例如 72 表示生成72小时轨迹。"
    )
    parser.add_argument(
        "--time-step-hours",
        type=float,
        default=None,
        help="覆盖 config.TIME_STEP_HOURS（用于提高采样密度）。例如 0.05 表示每步3分钟。"
    )
    parser.add_argument(
        "--pred-style",
        type=str,
        choices=["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"],
        default="solid",
        help="预测曲线的线型（默认 solid）。"
    )
    parser.add_argument(
        "--pred-width",
        type=int,
        default=3,
        help="预测曲线线宽（默认 3）。"
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="禁用可视化中的回退策略（出现 NaN/Inf 时保持断线，便于诊断）。"
    )
    parser.add_argument(
        "--mark-fallback",
        action="store_true",
        help="在图中标记发生回退的点（橙色小圆点）。仅当未禁用回退时有效。"
    )
    parser.add_argument(
        "--no-error-plot",
        action="store_true",
        help="禁用误差时间序列图（仅显示3D轨道）。"
    )
    parser.add_argument(
        "--no-metrics-export",
        action="store_true",
        help="禁用指标导出到CSV文件。"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="批量验证时的卫星数量限制（从group中随机选择）。与--satellite-ids互斥。"
    )
    parser.add_argument(
        "--extend-prediction",
        action="store_true",
        help="将预测轨迹通过多步滚动扩展（使用 predict_step）以接近真实轨道时长。注意：计算量较大，且当前为实验功能。"
    )
    parser.add_argument(
        "--rollout-hours",
        type=float,
        default=None,
        help="多步滚动的目标时长（小时）。优先级高于 --extend-prediction 的自动长度。如果未设置，将按 --extend-prediction 的策略决定步数。"
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=None,
        help="多步滚动的步数（每步为 TIME_STEP_HOURS）。优先级高于 --rollout-hours。"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["residual", "residual_simplified", "absolute", "absolute_simplified", "auto"],
        default="auto",
        help="选择模型类型：residual(残差完整), residual_simplified(残差简化), absolute(绝对完整), absolute_simplified(绝对简化), auto(自动检测最佳)"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="自定义模型路径（优先级高于--model参数）。例如: models/my_model.pth"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出所有可用模型并退出"
    )
    args = parser.parse_args()

    # 模型路径映射
    from pathlib import Path
    model_map = {
        "residual": "models/best_model_residual.pth",
        "residual_simplified": "models/best_model_residual_simplified.pth",
        "absolute": "models/best_model_absolute.pth",
        "absolute_simplified": "models/best_model_absolute_simplified.pth",
    }
    
    # 列出可用模型
    if args.list_models:
        print("\n📦 可用模型列表:")
        for model_type, model_path in model_map.items():
            exists = "✅" if Path(model_path).exists() else "❌"
            size_info = ""
            if Path(model_path).exists():
                size_mb = Path(model_path).stat().st_size / (1024 * 1024)
                size_info = f" ({size_mb:.1f} MB)"
            print(f"  {exists} {model_type:25s} -> {model_path}{size_info}")
        print("\n使用方式: --model <模型类型> 或 --model-path <自定义路径>")
        return
    
    # 确定使用的模型路径
    if args.model_path:
        # 优先使用自定义路径
        model_paths = [args.model_path]
        model_type_str = f"自定义模型 ({args.model_path})"
        # 从路径推断模型类型
        force_absolute = "absolute" in args.model_path.lower()
    elif args.model == "auto":
        # 自动模式：优先使用simplified版本（更快），然后是完整版本
        model_paths = [
            "models/best_model_absolute_simplified.pth",
            "models/best_model_residual_simplified.pth",
            "models/best_model_absolute.pth",
            "models/best_model_residual.pth",
        ]
        model_type_str = "自动选择（优先简化模型）"
        force_absolute = True  # 默认绝对模式更直观
    else:
        # 使用指定模型
        model_paths = [model_map[args.model]]
        model_type_str = args.model
        force_absolute = "absolute" in args.model
    
    # 检查模型是否存在
    available_models = [p for p in model_paths if Path(p).exists()]
    if not available_models:
        print(f"❌ 未找到可用模型。请检查以下路径:")
        for p in model_paths:
            print(f"  - {p}")
        print("\n提示: 使用 --list-models 查看所有可用模型")
        return
    
    selected_model = available_models[0]
    print(f"\n🤖 模型配置:")
    print(f"  类型: {model_type_str}")
    print(f"  路径: {selected_model}")
    print(f"  大小: {Path(selected_model).stat().st_size / (1024 * 1024):.1f} MB")
    mode_desc = '绝对轨道预测' if force_absolute else 'SGP4残差修正'
    print(f"  模式: {mode_desc}")
    print(f"  推理处理: {'直接输出绝对坐标' if force_absolute else '输出残差 → 叠加SGP4基线'}")

    print("\n🛰️  正在初始化服务并获取最新轨道数据...")
    graph_builder = SatelliteGraphBuilder(strategy='hybrid', max_distance=config.MAX_DISTANCE)
    service = SatellitePredictionService(
        model_paths=available_models,
        graph_builder=graph_builder,
        force_absolute=force_absolute
    )

    # 运行时可选覆盖：延长时间范围或提高采样密度
    if args.total_hours is not None and args.total_hours > 0:
        print(f"⏱️  覆盖 TOTAL_HOURS: {config.TOTAL_HOURS} -> {args.total_hours}")
        config.TOTAL_HOURS = args.total_hours
    if args.time_step_hours is not None and args.time_step_hours > 0:
        print(f"⏱️  覆盖 TIME_STEP_HOURS: {config.TIME_STEP_HOURS} -> {args.time_step_hours}")
        config.TIME_STEP_HOURS = args.time_step_hours

    try:
        await service.update_satellite_data([args.group])
    except Exception as e:
        print(f"❌ 获取卫星数据失败: {e}")
        return

    available_ids = set(service.satellite_db.index)
    
    # 批量验证模式：随机采样
    if args.batch_size and args.batch_size > 0:
        if args.satellite_ids:
            print("⚠️  --batch-size 和 --satellite-ids 不能同时使用，将使用批量模式")
        import random
        sample_size = min(args.batch_size, len(available_ids))
        valid_ids = random.sample(list(available_ids), sample_size)
        print(f"🎲 批量验证模式：从 {len(available_ids)} 颗卫星中随机选择 {sample_size} 颗")
    else:
        if not args.satellite_ids:
            print("❌ 必须提供 --satellite-ids 或 --batch-size")
            return
        invalid_ids = set(args.satellite_ids) - available_ids
        if invalid_ids:
            print(f"⚠️  以下ID无效: {', '.join(invalid_ids)}")
        valid_ids = list(set(args.satellite_ids) & available_ids)
        if not valid_ids:
            print("❌ 无有效卫星ID")
            return

    # 提取真实轨迹
    actual_trajectories = {}
    for sat_id in valid_ids:
        positions = np.array(service.satellite_db.loc[sat_id]['positions'])
        if positions.shape[1] != 3:
            print(f"⚠️  {sat_id} 真实轨迹非 (N,3)，跳过")
            continue
        actual_trajectories[sat_id] = positions

    # 获取并处理预测轨迹
    predicted_trajectories = {}
    fallback_points = {sid: [] for sid in valid_ids}
    
    if args.predict:
        print("🧠  正在生成模型预测...")
        try:
            # 路径一：多步滚动扩展预测（优先）
            rollout_steps = None
            if args.rollout_steps is not None and args.rollout_steps > 0:
                rollout_steps = int(args.rollout_steps)
            elif args.rollout_hours is not None and args.rollout_hours > 0:
                rollout_steps = int(round(args.rollout_hours / config.TIME_STEP_HOURS))

            if args.extend_prediction or rollout_steps:
                # 初始化状态（time_idx=0, 使用 SEQ_LEN 作为起始窗口）
                service.initialize_state(valid_ids, group_name=args.group)

                # 若未显式指定步数，则尝试扩展到与真实长度接近（但避免过大计算量）
                if rollout_steps is None:
                    # 真实长度（N） - 已用作条件窗口（SEQ_LEN）
                    sample_id = valid_ids[0]
                    actual_len = len(service.satellite_db.loc[sample_id]['positions'])
                    rollout_steps = max(0, actual_len - config.SEQ_LEN)
                    # 给出温和上限，防止一次性滚动过多（用户可用 --rollout-steps/--rollout-hours 覆盖）
                    soft_cap = 1000
                    if rollout_steps > soft_cap:
                        print(f"⚠️  自动计算的滚动步数较大（{rollout_steps}），将先限制为 {soft_cap}。可用 --rollout-steps 显式扩大。")
                        rollout_steps = soft_cap

                print(f"🔁  多步滚动预测: {rollout_steps} 步，每步 {config.TIME_STEP_HOURS} 小时，共约 {rollout_steps * config.TIME_STEP_HOURS:.2f} 小时")

                # 预取基线（用于残差模式下构造绝对轨迹）
                baseline_positions = {sid: np.array(service.satellite_db.loc[sid]['positions']) for sid in valid_ids}
                baseline_velocities = {sid: np.array(service.satellite_db.loc[sid]['velocities']) for sid in valid_ids}

                # 为每颗卫星准备收集容器
                collected = {sid: [] for sid in valid_ids}

                # 逐步滚动
                for k in range(rollout_steps):
                    step_out = service.predict_step()
                    for sid in valid_ids:
                        step_seq = np.array(step_out[str(sid)]['mean_trajectory'])
                        # 取第 1 个预测步（与内部状态更新一致）
                        if step_seq.ndim == 2 and step_seq.shape[0] >= 1:
                            y_step = step_seq[0]
                        else:
                            # 兼容奇异形状
                            y_step = step_seq.squeeze()

                        # y_step 可能是 6 维 [x,y,z,vx,vy,vz] 或 3 维
                        if y_step.shape[-1] == 6:
                            pos_res = y_step[:3]
                            vel_res = y_step[3:]
                        elif y_step.shape[-1] == 3:
                            pos_res = y_step
                            vel_res = None
                        else:
                            print(f"⚠️  {sid} 第{k}步输出维度异常：{y_step.shape}，跳过")
                            continue

                        # 残差模式：根据实际加载的模型类型决定是否叠加基线
                        # 关键修正：使用 force_absolute 标志而非全局 config.RESIDUAL_LEARNING
                        is_residual_model = not force_absolute  # residual 模型时 force_absolute=False
                        
                        if is_residual_model and (not config.PREDICTION_DECOUPLE_BASELINE):
                            # 残差模型输出：需要叠加 SGP4 基线才能得到绝对坐标
                            idx = config.SEQ_LEN + k
                            if idx < baseline_positions[sid].shape[0]:
                                base_pos = baseline_positions[sid][idx]
                                abs_pos = base_pos + pos_res
                            else:
                                # 超出基线范围时，退化为残差近似
                                abs_pos = pos_res
                        else:
                            # 绝对模型输出：直接使用反归一化的坐标
                            abs_pos = pos_res

                        # 数值健壮性：NaN/Inf 处理
                        if not np.all(np.isfinite(abs_pos)):
                            if args.no_fallback:
                                # 直接保留断点（NaN），让 Plotly 断线，方便排查
                                abs_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
                            else:
                                # 回退到基线或上一帧，保持连续性
                                did_fallback = False
                                if is_residual_model and 'base_pos' in locals() and np.all(np.isfinite(base_pos)):
                                    abs_pos = base_pos
                                    did_fallback = True
                                elif collected[sid]:
                                    abs_pos = collected[sid][-1]
                                    did_fallback = True
                                else:
                                    # 无可回退，保留断点
                                    abs_pos = np.array([np.nan, np.nan, np.nan], dtype=float)
                                if did_fallback and args.mark_fallback:
                                    fallback_points[sid].append(abs_pos)

                        collected[sid].append(abs_pos)

                # 汇总为轨迹
                for sid in valid_ids:
                    if collected[sid]:
                        predicted_trajectories[sid] = np.vstack(collected[sid])

                # 打印回退统计
                if not args.no_fallback:
                    total_fallbacks = sum(len(v) for v in fallback_points.values())
                    if total_fallbacks > 0:
                        print("ℹ️  回退统计（仅可视化）：")
                        for sid in valid_ids:
                            if fallback_points[sid]:
                                print(f"  - {sid}: 回退 {len(fallback_points[sid])} 次")

            else:
                # 路径二：单次前馈预测（长度受模型 PRED_LEN 限制）
                predictions_response = service.predict_orbits(
                    valid_ids, prediction_horizon=args.prediction_horizon
                )
                
                # 是否为残差模型（需要叠加 SGP4 基线）
                is_residual_model = not force_absolute
                print(f"[调试] 模型类型: {'残差模式' if is_residual_model else '绝对模式'}, force_absolute={force_absolute}")
                print(f"[调试] PREDICTION_DECOUPLE_BASELINE: {config.PREDICTION_DECOUPLE_BASELINE}")
                
                for sat_id, data in predictions_response.items():
                    raw_traj = np.array(data['mean_trajectory'])
                    print(f"\n[调试] {sat_id} 原始预测形状: {raw_traj.shape}")
                    print(f"[调试] {sat_id} 原始预测范围: x∈[{raw_traj[:, 0].min():.3f}, {raw_traj[:, 0].max():.3f}]")

                    # 自动处理6维状态向量 [x,y,z,vx,vy,vz]
                    if raw_traj.shape[1] == 6:
                        pos_pred = raw_traj[:, :3]  # [T, 3]
                        print(f"[调试] {sat_id} 已截取位置部分，新形状: {pos_pred.shape}")
                    elif raw_traj.shape[1] == 3:
                        pos_pred = raw_traj
                        print(f"[调试] {sat_id} 使用完整3维输出")
                    else:
                        print(f"❌ {sat_id} 预测维度异常（{raw_traj.shape[1]}），跳过")
                        continue
                    
                    print(f"[调试] {sat_id} 位置预测范围: x∈[{pos_pred[:, 0].min():.3f}, {pos_pred[:, 0].max():.3f}] km")
                    
                    # 残差模型：需要叠加 SGP4 基线
                    if is_residual_model and (not config.PREDICTION_DECOUPLE_BASELINE):
                        print(f"[调试] {sat_id} 进入残差处理分支")
                        if sat_id in service.satellite_db.index:
                            baseline_pos = np.array(service.satellite_db.loc[sat_id]['positions'])
                            print(f"[调试] {sat_id} 基线形状: {baseline_pos.shape}")
                            # 从 SEQ_LEN 开始取预测步数对应的基线
                            start_idx = config.SEQ_LEN
                            end_idx = start_idx + pos_pred.shape[0]
                            print(f"[调试] {sat_id} 基线索引范围: [{start_idx}:{end_idx}]")
                            if end_idx <= baseline_pos.shape[0]:
                                baseline_segment = baseline_pos[start_idx:end_idx]
                                print(f"[调试] {sat_id} 基线片段范围: x∈[{baseline_segment[:, 0].min():.1f}, {baseline_segment[:, 0].max():.1f}] km")
                                print(f"[调试] {sat_id} 残差范围: x∈[{pos_pred[:, 0].min():.3f}, {pos_pred[:, 0].max():.3f}] km")
                                traj = pos_pred + baseline_segment
                                print(f"[调试] {sat_id} ✅ 残差 + 基线 = x∈[{traj[:, 0].min():.1f}, {traj[:, 0].max():.1f}] km")
                            else:
                                print(f"⚠️  {sat_id} 基线长度不足（需要 {end_idx}，仅有 {baseline_pos.shape[0]}），直接使用残差输出")
                                traj = pos_pred
                        else:
                            print(f"⚠️  {sat_id} 未找到基线数据，直接使用残差输出")
                            traj = pos_pred
                    else:
                        # 绝对模型：直接使用输出
                        print(f"[调试] {sat_id} 绝对模式：直接使用模型输出")
                        traj = pos_pred

                    # 检查数值有效性
                    if traj.size == 0:
                        print(f"⚠️  {sat_id} 预测为空，跳过")
                        continue
                    if np.isnan(traj).any() or np.isinf(traj).any():
                        print(f"⚠️  {sat_id} 预测含 NaN/Inf，跳过")
                        continue
                    if np.allclose(traj, 0):
                        print(f"⚠️  {sat_id} 预测全为零，跳过")
                        continue

                    print(f"[调试] {sat_id} 预测范围: x∈[{traj[:,0].min():.1f}, {traj[:,0].max():.1f}] km")
                    predicted_trajectories[sat_id] = traj

        except Exception as e:
            print(f"❌ 生成预测失败: {e}")
            import traceback
            traceback.print_exc()

    actual_for_plot = dict(actual_trajectories)

    if predicted_trajectories:
        if args.short_window:
            # 仅对比预测窗口：裁剪真实轨道与预测等长（从 SEQ_LEN 开始，或靠尾部对齐）
            seq_len = config.SEQ_LEN
            for sat_id, pred_traj in predicted_trajectories.items():
                actual_traj = actual_for_plot.get(sat_id)
                if actual_traj is None:
                    continue

                pred_len = pred_traj.shape[0]
                start_idx = seq_len if actual_traj.shape[0] >= seq_len + pred_len else max(0, actual_traj.shape[0] - pred_len)
                actual_slice = actual_traj[start_idx:start_idx + pred_len]

                if actual_slice.shape[0] != pred_len:
                    actual_slice = _resample_trajectory(actual_slice, pred_len)

                actual_for_plot[sat_id] = actual_slice
        else:
            # 显示全时长真实轨道：把预测插值追平显示长度
            for sat_id, pred_traj in predicted_trajectories.items():
                actual_traj = actual_for_plot.get(sat_id)
                if actual_traj is None:
                    continue
                if actual_traj.shape[0] > pred_traj.shape[0]:
                    predicted_trajectories[sat_id] = _resample_trajectory(pred_traj, actual_traj.shape[0])

    # 可视化
    print("🎨  正在生成3D可视化图表...")
    plot_orbits(
        trajectories=actual_for_plot,
        predictions=predicted_trajectories if predicted_trajectories else None,
        title=f"模型验证: {', '.join(valid_ids[:5])}{'...' if len(valid_ids) > 5 else ''}",
        output_file=args.output,
        upsample_factor=args.upsample_factor,
        pred_line_style=args.pred_style,
        pred_line_width=args.pred_width,
        fallback_markers=(fallback_points if (fallback_points and args.mark_fallback and not args.no_fallback) else None),
        show_error_plot=(not args.no_error_plot and bool(predicted_trajectories)),
        export_metrics=(not args.no_metrics_export),
    )


if __name__ == '__main__':
    asyncio.run(main())
    
    # 使用示例：
    # 0. 列出所有可用模型
    # python visualize_orbit.py --list-models
    
    # 1. 单颗卫星验证（默认自动选择最佳模型）
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --output validation_single.html
    
    # 2. 使用特定模型进行验证
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model residual --output val_residual.html
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model absolute_simplified --output val_abs_simple.html
    
    # 3. 批量验证（随机抽取10颗卫星，使用简化模型）
    # python visualize_orbit.py --batch-size 10 --predict --model absolute_simplified --output validation_batch.html
    
    # 4. 多模型对比（需要多次运行）
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model residual --output compare_residual.html
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model absolute --output compare_absolute.html
    
    # 5. 自定义模型路径
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model-path checkpoints/checkpoint_epoch_100.pth --output custom.html
    
    # 6. 长时预测验证（多步滚动，使用完整模型）
    # python visualize_orbit.py --satellite-ids STARLINK-1209 --predict --model absolute --extend-prediction --rollout-hours 6 --output rollout_6h.html
    
    # 7. 高精度验证（关闭回退策略，方便诊断NaN）
    # python visualize_orbit.py --batch-size 5 --predict --model residual_simplified --no-fallback --output debug_validation.html
