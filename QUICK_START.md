# 星座预测快速开始

## ✅ 已实现功能

1. **predict_constellation.py** - 星座整体预测
2. **analyze_constellation.py** - 结果分析（需要 matplotlib）
3. **workflow_constellation.py** - 一键式工作流
4. **test_constellation.py** - 自动化测试

## 🚀 立即开始

### 最简单的测试（3颗卫星）

```powershell
python predict_constellation.py --groups starlink --max-sats 3 --output results/test.parquet
```

### 中等规模测试（50颗卫星）

```powershell
python predict_constellation.py --groups starlink --max-sats 50 --batch-size 10 --output results/starlink_50.parquet
```

### 完整星座预测

```powershell
# OneWeb 完整星座（约600颗）
python predict_constellation.py --groups oneweb --batch-size 100 --output results/oneweb_full.parquet

# Starlink 完整星座（8000+颗，需要较长时间）
python predict_constellation.py --groups starlink --batch-size 200 --output results/starlink_full.parquet
```

## 📊 输出说明

预测完成后会显示：

```
================================================================================
📊 星座预测统计
================================================================================
  总卫星数: 3
  成功预测: 3 (100.0%)
  总耗时: 45.23 秒
  平均耗时: 15.077 秒/颗

  位置预测精度:
    平均 RMSE: 12.456 km
    中位数 RMSE: 8.234 km
    最小 RMSE: 0.123 km
    最大 RMSE: 45.789 km
    标准差: 15.678 km
================================================================================

💾 预测结果已保存到: results/test.parquet
```

## 🔧 常用参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--groups` | 星座组（必需） | `--groups starlink oneweb` |
| `--max-sats` | 限制卫星数量 | `--max-sats 100` |
| `--batch-size` | 批处理大小 | `--batch-size 50` |
| `--model` | 模型类型 | `--model residual` 或 `--model absolute` |
| `--horizon` | 预测步数 | `--horizon 48` (48小时) |
| `--output` | 输出文件 | `--output results/my_pred.parquet` |
| `--format` | 输出格式 | `--format csv` 或 `--format json` |
| `--device` | 计算设备 | `--device cuda` 或 `--device cpu` |

## ⚠️ 重要提示

1. **首次运行较慢**：需要下载 TLE 数据（Starlink 约1-2分钟）
2. **显存需求**：
   - 小规模（<100颗）：2GB
   - 中等（100-1000颗）：4GB
   - 大规模（>1000颗）：6-8GB
3. **基线叠加**：默认会叠加基线；如需关闭，设置 `config.PREDICTION_DECOUPLE_BASELINE = True`

## 📝 输出文件内容

Parquet/CSV/JSON 文件包含：
- `satellite_id`: 卫星标识
- `predicted_positions`: 预测位置 [[x,y,z], ...]
- `predicted_velocities`: 预测速度 [[vx,vy,vz], ...]
- `timestamps`: 时间戳序列
- `position_rmse_km`: 位置误差（km）
- `velocity_rmse_km_s`: 速度误差（km/s）
- `prediction_steps`: 预测步数
- `model_type`: 模型类型

## 🐛 故障排查

### 错误：CUDA out of memory
```powershell
# 减小批大小
python predict_constellation.py --groups starlink --batch-size 20

# 或使用 CPU
python predict_constellation.py --groups starlink --device cpu
```

### 错误：预测结果全为零/NaN
```powershell
# 检查配置
python -c "from config import config; print(f'PREDICTION_DECOUPLE_BASELINE={config.PREDICTION_DECOUPLE_BASELINE}')"

# 应该输出: PREDICTION_DECOUPLE_BASELINE=False
```

### 网络超时
```powershell
# 先限制数量测试
python predict_constellation.py --groups starlink --max-sats 10
```

## 📚 更多信息

- 详细使用指南：`CONSTELLATION_PREDICTION_GUIDE.md`
- 实现说明：`CONSTELLATION_IMPLEMENTATION.md`
- 项目文档：`.github/copilot-instructions.md`

## ✨ 快速验证

运行完整测试：
```powershell
python test_constellation.py
```

使用工作流：
```powershell
python workflow_constellation.py quick-test --group starlink --max-sats 20
```
