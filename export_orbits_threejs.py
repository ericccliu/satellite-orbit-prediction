"""
导出轨道数据供 Three.js/WebGL 动画使用

该脚本将 Feather/Parquet/CSV/JSON 轨道数据转换为:
1. positions.bin  (Float32Array, 形状: [num_timesteps, num_satellites, 3])
2. orbit_metadata.json  (描述元信息)

示例用法:
  python export_orbits_threejs.py data/starlink_72h.feather --max-sats 2000 --output-dir webviz/starlink
  python export_orbits_threejs.py data/starlink_72h.feather --satellite-ids STARLINK-1209 STARLINK-1234 --output-dir webviz/pair --sample-step 2

导出的数据可直接被 threejs_orbit_viewer.html 加载。
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional

from config import logger

SUPPORTED_EXTENSIONS = {".feather", ".parquet", ".csv", ".json"}


def _load_dataframe(data_path: Path) -> pd.DataFrame:
    """根据文件扩展名加载轨道数据表"""
    if data_path.suffix == ".feather":
        df = pd.read_feather(data_path)
    elif data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
        for col in ["positions", "velocities", "sgp4_positions", "timestamps"]:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: json.loads(x) if isinstance(x, str) and pd.notna(x) else x
                )
    elif data_path.suffix == ".json":
        df = pd.read_json(data_path, orient="records")
    else:
        raise ValueError(f"不支持的文件格式: {data_path.suffix}")

    if "satellite_id" in df.columns:
        df.set_index("satellite_id", inplace=True)
    return df


def _select_satellites(
    df: pd.DataFrame,
    satellite_ids: Optional[List[str]],
    max_satellites: Optional[int],
) -> pd.DataFrame:
    """根据需求筛选卫星条目"""
    if satellite_ids:
        valid_ids = [sid for sid in satellite_ids if sid in df.index]
        missing = [sid for sid in satellite_ids if sid not in df.index]
        if missing:
            logger.warning(f"⚠️ 下列卫星ID不存在数据中: {', '.join(missing)}")
        df = df.loc[valid_ids]
        logger.info(f"🎯 选取指定卫星 {len(df)} 颗")
    elif max_satellites and len(df) > max_satellites:
        df = df.sample(n=max_satellites, random_state=42)
        logger.info(f"🎲 随机抽样 {len(df)} 颗卫星用于导出")
    else:
        logger.info(f"📌 导出全部 {len(df)} 颗卫星")
    return df


def _stack_positions(df: pd.DataFrame, sample_step: int) -> np.ndarray:
    """堆叠并返回形状为 [T, N, 3] 的位置数组"""
    positions_list = []
    min_timesteps = None

    for sat_id, row in df.iterrows():
        # 处理嵌套列表：统一展开为 (T, 3) 数组
        raw_pos = row["positions"]
        
        # 检查是否为对象数组或嵌套列表
        if isinstance(raw_pos, np.ndarray) and raw_pos.dtype == object:
            # 对象数组：逐元素转换
            pos = np.array([np.array(p, dtype=np.float32) for p in raw_pos], dtype=np.float32)
        elif isinstance(raw_pos, (list, tuple)):
            # 纯列表：转为数组
            pos = np.array([[float(x) for x in p] for p in raw_pos], dtype=np.float32)
        elif isinstance(raw_pos, np.ndarray):
            # 已是正常数组
            pos = raw_pos.astype(np.float32)
        else:
            raise TypeError(f"卫星 {sat_id} 位置数据类型异常: {type(raw_pos)}")
        
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"卫星 {sat_id} 位置数组形状异常: {pos.shape}")

        if sample_step > 1:
            pos = pos[::sample_step]

        positions_list.append(pos)
        min_timesteps = pos.shape[0] if min_timesteps is None else min(min_timesteps, pos.shape[0])

    if min_timesteps is None:
        raise ValueError("未找到任何有效轨道数据")

    logger.info(f"🕒 每条轨迹最小时间步数: {min_timesteps}")

    stacked = np.stack([pos[:min_timesteps] for pos in positions_list], axis=1)
    # stacked 形状: [T, N, 3]
    return stacked.astype(np.float32)


def export_for_threejs(
    data_path: Path,
    output_dir: Path,
    satellite_ids: Optional[List[str]] = None,
    max_satellites: Optional[int] = None,
    sample_step: int = 1,
):
    """主导出流程"""
    logger.info("=" * 80)
    logger.info("🚀 Three.js 轨道数据导出")
    logger.info("=" * 80)

    if data_path.suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"文件扩展名必须是 {SUPPORTED_EXTENSIONS}")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_dataframe(data_path)

    # 尝试读取伴随元数据文件
    metadata_path = data_path.with_name(data_path.stem + "_metadata.json")
    original_metadata = None
    if metadata_path.exists():
        try:
            original_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            logger.info(f"ℹ️  读取原始元数据: {metadata_path}")
        except Exception as exc:
            logger.warning(f"⚠️  无法解析元数据文件 {metadata_path}: {exc}")
    selected_df = _select_satellites(df, satellite_ids, max_satellites)

    positions = _stack_positions(selected_df, sample_step=sample_step)
    num_timesteps, num_satellites, _ = positions.shape

    logger.info(f"📊 导出形状: 时间步 {num_timesteps} × 卫星 {num_satellites}")
    logger.info(f"  采样步长: {sample_step}")

    # 写入二进制位置文件
    bin_path = output_dir / "positions.bin"
    with bin_path.open("wb") as f:
        positions.tofile(f)
    logger.info(f"💾 已写入位置二进制: {bin_path}")

    # 元数据
    metadata = {
        "num_timesteps": int(num_timesteps),
        "num_satellites": int(num_satellites),
        "sample_step": int(sample_step),
        "satellite_ids": list(map(str, selected_df.index)),
        "data_order": "[time, satellite, xyz]",
    }

    if original_metadata and "time_step_hours" in original_metadata:
        metadata["time_step_hours"] = original_metadata["time_step_hours"]
    else:
        metadata["time_step_hours"] = None

    # 尝试读取原数据内的时间戳
    if "timestamps" in selected_df.columns:
        timestamps = selected_df["timestamps"].iloc[0]
        if isinstance(timestamps, (list, tuple)) and len(timestamps) >= num_timesteps:
            metadata["timestamps"] = timestamps[:num_timesteps]

    meta_path = output_dir / "orbit_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info(f"📝 元数据已写入: {meta_path}")

    logger.info("✅ 导出完成")


def main():
    parser = argparse.ArgumentParser(description="导出 Three.js 轨道动画数据")
    parser.add_argument("data_file", help="轨道数据文件路径 (.feather/.parquet/.csv/.json)")
    parser.add_argument("--output-dir", required=True, help="输出目录")
    parser.add_argument("--satellite-ids", nargs="*", help="指定卫星 ID 列表")
    parser.add_argument("--max-sats", type=int, default=None, help="最大卫星数量")
    parser.add_argument("--sample-step", type=int, default=1, help="时间降采样步长 (>=1)")

    args = parser.parse_args()

    data_path = Path(args.data_file)
    output_dir = Path(args.output_dir)

    export_for_threejs(
        data_path=data_path,
        output_dir=output_dir,
        satellite_ids=args.satellite_ids,
        max_satellites=args.max_sats,
        sample_step=max(1, args.sample_step),
    )


if __name__ == "__main__":
    main()
