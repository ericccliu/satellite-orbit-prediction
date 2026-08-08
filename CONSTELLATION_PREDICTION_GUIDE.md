# 星座整体级别预测使用指南

## 快速开始

### 1. 小规模测试（推荐先测试）

```powershell
# 测试 Starlink 前 50 颗卫星
python predict_constellation.py --groups starlink --max-sats 50 --batch-size 10 --output results/test_starlink.parquet

# 查看结果
python analyze_constellation.py results/test_starlink.parquet --plot
```

### 2. 中等规模预测

```powershell
# 预测 OneWeb 星座（约 600+ 颗卫星）
python predict_constellation.py --groups oneweb --batch-size 100 --output results/oneweb_pred.parquet

# 分析结果
python analyze_constellation.py results/oneweb_pred.parquet --full-report --output-dir analysis/oneweb/
```

### 3. 大规模星座预测

```powershell
# 预测完整 Starlink 星座（8000+ 颗卫星）
# 注意：需要较大内存和较长时间
python predict_constellation.py --groups starlink --batch-size 200 --output results/starlink_full.parquet --device cuda

# 生成完整分析报告
python analyze_constellation.py results/starlink_full.parquet --full-report --output-dir analysis/starlink/
```

### 4. 多星座联合预测

```powershell
# 预测多个星座
python predict_constellation.py --groups starlink oneweb iridium-next --batch-size 150 --output results/multi_constellation.parquet

# 分析
python analyze_constellation.py results/multi_constellation.parquet --worst 50 --best 50 --plot
```

## 参数说明

### predict_constellation.py 参数

- `--groups`: 星座组名称（必需）
  - 可选: starlink, oneweb, iridium-next, globalstar, gps-ops 等
  - 支持多个: `--groups starlink oneweb`

- `--model`: 模型类型
  - `residual`: 残差模型（默认，基于 SGP4 修正）
  - `absolute`: 绝对模型（端到端预测）
  - `residual_simplified`: 轻量级残差模型
  - `absolute_simplified`: 轻量级绝对模型

- `--model-path`: 自定义模型路径（可选）
  - 示例: `--model-path checkpoints/epoch_100.pth`

- `--horizon`: 预测时间步长
  - 默认: 24 步（约 24 小时）
  - 示例: `--horizon 48` (48 小时)

- `--batch-size`: 批处理大小
  - 默认: 100
  - 建议: 显存充足时可用 200-500

- `--max-sats`: 限制卫星数量（测试用）
  - 示例: `--max-sats 100`

- `--output`: 输出文件路径
  - 默认: results/constellation_predictions.parquet

- `--format`: 输出格式
  - `parquet`: 高效二进制格式（推荐）
  - `csv`: 文本格式（兼容性好）
  - `json`: JSON 格式

- `--device`: 计算设备
  - `cuda`: GPU（推荐）
  - `cpu`: CPU

### analyze_constellation.py 参数

- `results_file`: 预测结果文件（必需）

- `--plot`: 生成误差分布图

- `--plot-output`: 图表输出路径

- `--worst N`: 导出预测最差的 N 颗卫星

- `--best N`: 导出预测最好的 N 颗卫星

- `--full-report`: 生成完整分析报告

- `--output-dir`: 输出目录

## 输出文件说明

### 预测结果文件（.parquet/.csv/.json）

包含以下字段:
- `satellite_id`: 卫星ID
- `predicted_positions`: 预测位置序列 [[x,y,z], ...]
- `predicted_velocities`: 预测速度序列 [[vx,vy,vz], ...]
- `timestamps`: 时间戳序列
- `position_rmse_km`: 位置预测 RMSE（km）
- `velocity_rmse_km_s`: 速度预测 RMSE（km/s）
- `prediction_steps`: 预测步数
- `model_type`: 模型类型

### 分析报告目录

完整报告包含:
- `error_distribution.png`: 误差分布图
- `worst_cases.csv`: 预测最差的案例
- `best_cases.csv`: 预测最好的案例
- `statistics_report.json`: 统计数据 JSON

## 性能参考

基于 NVIDIA RTX 系列 GPU:

| 星座规模 | 卫星数量 | 批大小 | 预估时间 | 显存需求 |
|---------|---------|--------|---------|---------|
| 小规模测试 | 50 | 10 | ~1 分钟 | 2 GB |
| OneWeb | 600+ | 100 | ~5-8 分钟 | 4 GB |
| Starlink | 8000+ | 200 | ~40-60 分钟 | 6-8 GB |
| 多星座 | 10000+ | 200 | ~60-90 分钟 | 8 GB |

CPU 模式下时间约为 GPU 的 5-10 倍。

## 故障排查

### 显存不足 (CUDA out of memory)

```powershell
# 减小批大小
python predict_constellation.py --groups starlink --batch-size 50

# 或使用 CPU
python predict_constellation.py --groups starlink --device cpu
```

### 网络超时（TLE 获取失败）

```powershell
# 先限制数量测试
python predict_constellation.py --groups starlink --max-sats 100

# 检查网络连接或稍后重试
```

### 预测结果全为 NaN

- 检查模型文件是否存在: `ls models/`
- 确认配置 `PREDICTION_DECOUPLE_BASELINE=False`（残差模式）
- 使用 `--model absolute` 尝试绝对模式

## 高级用法

### 1. 自定义预测时长

```powershell
# 预测 72 小时（72 步）
python predict_constellation.py --groups starlink --horizon 72 --max-sats 100
```

### 2. 导出为 CSV 便于 Excel 分析

```powershell
python predict_constellation.py --groups oneweb --output results/oneweb.csv --format csv
```

### 3. 分析特定误差范围

```python
import pandas as pd

# 加载结果
results = pd.read_parquet('results/starlink_pred.parquet')

# 筛选误差 > 100 km 的卫星
high_error = results[results['position_rmse_km'] > 100]
print(f"高误差卫星数量: {len(high_error)}")
print(high_error[['satellite_id', 'position_rmse_km']])
```

### 4. 批量对比不同模型

```powershell
# 残差模型
python predict_constellation.py --groups starlink --max-sats 200 --model residual --output results/residual.parquet

# 绝对模型
python predict_constellation.py --groups starlink --max-sats 200 --model absolute --output results/absolute.parquet

# 对比分析
python analyze_constellation.py results/residual.parquet
python analyze_constellation.py results/absolute.parquet
```

## 注意事项

1. **首次运行会下载 TLE 数据**，Starlink 星座较大可能需要 1-2 分钟

2. **残差模式要求** `PREDICTION_DECOUPLE_BASELINE=False`，否则输出为零

3. **大规模预测建议分批**，例如先测试 100 颗，确认无误后再扩大规模

4. **结果文件较大**，完整 Starlink 星座预测结果约 500 MB - 1 GB

5. **时间同步**: 确保系统时间准确，TLE 数据有时效性

## 后续扩展

可以基于预测结果进行:
- 碰撞风险分析
- 覆盖率计算
- 轨道演化研究
- 异常检测
- 模型性能对比
