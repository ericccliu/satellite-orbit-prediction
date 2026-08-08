# 轨道数据生成指南

## 概述

`generate_orbit_data.py` 是基于 `visualize_orbit.py` 的数据获取逻辑提取的专用工具，用于批量生成训练就绪的轨道数据集。

## 核心优势

### 1. **复用成熟流程**
- 使用 `visualize_orbit.py` 中已验证的数据获取逻辑
- 自动处理 TLE → ECI 转换 → 图构建全流程
- 内置 SGP4 基线生成（支持残差学习）

### 2. **灵活配置**
- 支持多种卫星星座（Starlink/OneWeb/GPS等）
- 可调时间分辨率和时长
- 多种图构建策略
- 多种输出格式

### 3. **质量保证**
- 自动数据质量检查
- 导出元数据和图样本
- 完整的日志记录

## 快速开始

### 基础用法

```powershell
# 生成 Starlink 训练数据（默认 Feather 格式）
python generate_orbit_data.py --groups starlink --output data/starlink_train.feather

# 生成混合星座数据（限制数量）
python generate_orbit_data.py --groups starlink oneweb --max-sats 100 --output data/mixed_100.parquet --format parquet

# 生成高分辨率数据（小时间步，长时长）
python generate_orbit_data.py --groups starlink --time-step 0.05 --total-hours 48 --output data/high_res.feather
```

### 参数详解

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--groups` | Celestrak 卫星组（可多选） | 必需 |
| `--output` | 输出文件路径 | 必需 |
| `--max-sats` | 每组最大卫星数量 | 无限制 |
| `--format` | 输出格式 (feather/parquet/json/csv) | feather |
| `--graph-strategy` | 图构建策略 | hybrid |
| `--max-distance` | 边连接最大距离（km） | config.MAX_DISTANCE |
| `--time-step` | 时间步长（小时） | config.TIME_STEP_HOURS |
| `--total-hours` | 总时长（小时） | config.TOTAL_HOURS |
| `--no-graph` | 不导出图样本 | 导出 |

## 实际应用场景

### 场景 1: 解决零长度样本问题

**问题**: 训练时出现 `RuntimeError: cannot reshape tensor of 0 elements`

**原因**: 数据集中某些卫星轨道长度不足（< SEQ_LEN + PRED_LEN）

**解决方案**: 生成更长时间跨度的数据

```powershell
# 生成 72 小时轨道数据（原来可能只有 24 小时）
python generate_orbit_data.py --groups starlink --total-hours 72 --output data/starlink_72h.feather

# 或提高采样密度（更多时间步）
python generate_orbit_data.py --groups starlink --time-step 0.5 --total-hours 48 --output data/starlink_dense.feather
```

### 场景 2: 多星座混合训练

```powershell
# 生成平衡的混合数据集
python generate_orbit_data.py --groups starlink oneweb --max-sats 200 --output data/mixed_400.feather

# 包含多个 GNSS 星座
python generate_orbit_data.py --groups gps-ops galileo beidou --output data/gnss_all.feather
```

### 场景 3: 不同图策略对比

```powershell
# 生成轨道平面策略数据
python generate_orbit_data.py --groups starlink --graph-strategy orbital_plane --output data/starlink_plane.feather

# 生成距离策略数据
python generate_orbit_data.py --groups starlink --graph-strategy distance --max-distance 5000 --output data/starlink_dist.feather

# 生成多尺度策略数据
python generate_orbit_data.py --groups starlink --graph-strategy multiscale --output data/starlink_multiscale.feather
```

### 场景 4: 快速原型验证

```powershell
# 生成小规模测试数据（10 颗卫星）
python generate_orbit_data.py --groups starlink --max-sats 10 --output data/test_10.feather

# 快速迭代（短时长 + 大时间步）
python generate_orbit_data.py --groups starlink --max-sats 20 --time-step 1.0 --total-hours 12 --output data/quick_test.feather
```

## 输出文件结构

### 主数据文件

**Feather/Parquet 格式** (推荐，高效压缩)
```python
import pandas as pd
df = pd.read_feather('data/starlink_train.feather')
df.set_index('satellite_id', inplace=True)

# 列结构
# - satellite_id: 卫星ID (索引)
# - positions: List[List[float]], shape (T, 3), ECI 坐标 (km)
# - velocities: List[List[float]], shape (T, 3), ECI 速度 (km/s)
# - sgp4_positions: List[List[float]], SGP4 基线位置
# - sgp4_velocities: List[List[float]], SGP4 基线速度
# - orbital_elements: Dict, 轨道根数（可选）
```

### 辅助文件

**元数据** (`_metadata.json`)
```json
{
  "total_satellites": 100,
  "time_step_hours": 1.0,
  "total_hours": 24.0,
  "num_timesteps": 24,
  "graph_strategy": "hybrid",
  "data_columns": ["positions", "velocities", "sgp4_positions", "sgp4_velocities"],
  "residual_learning": true,
  "scale_position": 10.0,
  "scale_velocity": 0.01
}
```

**图样本** (`_graph_sample.npz`)
```python
import numpy as np
graph_data = np.load('data/starlink_train_graph_sample.npz')
edge_index = graph_data['edge_index']  # Shape: (2, E)
edge_attr = graph_data['edge_attr']    # Shape: (E, F)
```

## 与训练流程集成

### 方法 1: 替换预处理缓存

```powershell
# 1. 生成新数据集
python generate_orbit_data.py --groups starlink --total-hours 72 --output data/processed_satellites.feather

# 2. 直接训练（会自动加载 data/processed_satellites.feather）
python train_model.py --groups starlink --max-epochs 100
```

### 方法 2: 修改 `dataset.py` 加载路径

```python
# dataset.py 中修改
class SatelliteDataset(Dataset):
    def __init__(self, satellites_df=None, custom_data_path=None, ...):
        if custom_data_path:
            satellites_df = pd.read_feather(custom_data_path)
            satellites_df.set_index('satellite_id', inplace=True)
        # ... 其余逻辑不变
```

```powershell
# 训练时指定自定义数据
python train_model.py --data-path data/starlink_72h.feather --max-epochs 100
```

### 方法 3: 批量实验

```powershell
# 生成多个数据集变体
python generate_orbit_data.py --groups starlink --total-hours 24 --output data/exp1_24h.feather
python generate_orbit_data.py --groups starlink --total-hours 48 --output data/exp2_48h.feather
python generate_orbit_data.py --groups starlink --total-hours 72 --output data/exp3_72h.feather

# 依次训练对比
foreach ($data in @("exp1_24h", "exp2_48h", "exp3_72h")) {
    python train_model.py --data-path data/$data.feather --max-epochs 50
    Move-Item models/best_model_*.pth models/best_$data.pth
}
```

## 数据质量验证

### 检查生成的数据

```python
import pandas as pd
import numpy as np

# 加载数据
df = pd.read_feather('data/starlink_train.feather')
df.set_index('satellite_id', inplace=True)

# 基础统计
print(f"总卫星数: {len(df)}")
print(f"列: {df.columns.tolist()}")

# 检查轨道长度
pos_lengths = df['positions'].apply(lambda x: len(x) if isinstance(x, list) else x.shape[0])
print(f"轨道长度: min={pos_lengths.min()}, max={pos_lengths.max()}, mean={pos_lengths.mean():.1f}")

# 检查数值范围
sample_pos = np.array(df['positions'].iloc[0])
print(f"位置范围: [{sample_pos.min():.1f}, {sample_pos.max():.1f}] km")

# 验证 SGP4 基线存在
has_baseline = 'sgp4_positions' in df.columns
print(f"含 SGP4 基线: {has_baseline}")
```

### 可视化检查

```powershell
# 使用可视化工具验证生成的数据
python visualize_orbit.py --satellite-ids STARLINK-1209 --output validation.html
```

## 最佳实践

### 1. **时间配置建议**

| 用途 | time_step (h) | total_hours (h) | 说明 |
|------|--------------|----------------|------|
| 快速测试 | 1.0 | 12 | 快速验证代码逻辑 |
| 标准训练 | 1.0 | 24-48 | 平衡精度与计算量 |
| 高精度 | 0.5 | 48-72 | 更多样本，更长预测 |
| 实验对比 | 0.05 | 24 | 密集采样研究 |

### 2. **卫星数量建议**

- **原型验证**: 10-20 颗
- **调试训练**: 50-100 颗
- **正式训练**: 200-500 颗（Starlink 全量约 5000 颗）
- **性能测试**: 1000+ 颗

### 3. **格式选择建议**

- **Feather**: 最快，推荐日常使用
- **Parquet**: 跨平台兼容性最好，推荐分享数据
- **JSON**: 可读性强，调试用
- **CSV**: 兼容性强但体积大

### 4. **图策略选择**

| 策略 | 适用场景 | 计算量 |
|------|---------|--------|
| `orbital_plane` | 星座结构规整（如 Starlink） | 低 |
| `distance` | 强调空间邻近性 | 中 |
| `knn` | 密集连接 | 高 |
| `hybrid` | **通用场景（推荐）** | 中 |
| `multiscale` | 研究多尺度特征 | 高 |

## 常见问题

### Q1: 生成的数据太大怎么办？

**A**: 使用以下策略压缩：
1. 减少时间步数：`--total-hours 24`（而非 72）
2. 增大时间步长：`--time-step 2.0`（而非 1.0）
3. 限制卫星数量：`--max-sats 100`
4. 使用 Parquet 格式：`--format parquet`（比 JSON 小 5-10 倍）

### Q2: 如何验证数据与训练兼容？

**A**: 检查关键参数一致性
```python
import json
metadata = json.load(open('data/starlink_train_metadata.json'))
print(f"时间步长: {metadata['time_step_hours']} (应匹配 config.TIME_STEP_HOURS)")
print(f"总步数: {metadata['num_timesteps']} (应 >= config.SEQ_LEN + config.PRED_LEN)")
print(f"归一化尺度: {metadata['scale_position']} (应匹配 config.SCALE.POSITION_SCALE)")
```

### Q3: 能否增量更新数据集？

**A**: 目前不支持增量更新，建议：
1. 定期重新生成完整数据集（TLE 数据更新）
2. 或手动合并多个数据集：
```python
df1 = pd.read_feather('data/set1.feather')
df2 = pd.read_feather('data/set2.feather')
df_merged = pd.concat([df1, df2]).drop_duplicates(subset='satellite_id')
df_merged.to_feather('data/merged.feather')
```

## 下一步

生成数据后，可以：

1. **质量检查**: 使用 `visualize_orbit.py` 可视化验证
2. **开始训练**: `python train_model.py --data-path data/your_data.feather`
3. **对比实验**: 生成不同配置的数据集进行消融实验

---

**文档版本**: 1.0  
**最后更新**: 2025-11-18
