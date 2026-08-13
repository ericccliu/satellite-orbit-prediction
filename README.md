# 卫星轨道预测系统

## 项目概述

基于**时空图神经网络**的 LEO 卫星轨道预测系统，支持两种模型架构。

**核心原理**：系统学习 SGP4 基线与指定数值传播器/精密星历之间的**残差代理量**，推理时计算 `预测 = SGP4 + 模型残差`。这只表示对训练标签源的近似；TLE 种子生成的数值轨道不等同于真实轨道，也不保证达到精密定轨精度。

**模型架构**（通过 `config.MODEL_ARCHITECTURE` 切换）：
- **OrbitalTransformer**（默认，推荐）：并行图卷积 + RoPE 时间注意力 + DMS 交叉注意力解码器，无自回归误差累积
- **SatelliteSTGNN**（旧版）：GAT + 1D 时间卷积 + 自回归解码，保留用于旧模型 checkpoint 兼容

**数据流水线**：TLE 获取 → ECI 传播（SGP4 + 可选 HPOP）→ 图构建 → 残差训练 → 推理服务

## 快速上手（Windows PowerShell）

```powershell
# 创建隔离环境并安装核心依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 可选加速、空间天气和传播后端
python -m pip install -r requirements-optional.txt

# 交互式训练（含环境检查与提示）
python .\start_training.py

# 直接训练（非交互，默认使用 OrbitalTransformer）
python .\train_model.py

# 隔离的小规模 GMAT 残差训练（不会覆盖 models/ 下的正式检查点）
python .\train_model.py --tle-file data\smoke.tle --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels --total-hours 3 --time-step-hours 0.1 --seq-len 4 --pred-len 6 --max-epochs 2 --small-model --batch-size 4 --no-amp --full-horizon-only --output-model results\smoke\best.pth

# 使用同一份本地 TLE 做因果预报；在线输入只生成 SGP4，不生成未来 GMAT 标签
python .\predict_constellation.py --tle-file data\smoke.tle --model residual --model-path results\smoke\best.pth --horizon 6 --total-hours 3 --batch-size 1 --device cpu --output results\smoke\forecast.csv --format csv

# 在同一卫星划分和完整预测时域上比较 SGP4、训练均值、Ridge 与多个检查点
python .\compare_baselines.py --data-file results\benchmark\processed_satellites.json --source-tle results\benchmark\benchmark.tle --checkpoint transformer=results\benchmark\transformer.pth --checkpoint stgnn=results\benchmark\stgnn.pth --allow-gmat-tle-experiment --allow-experimental-numerical-labels --output results\benchmark\comparison.json

# 使用旧版 STGNN 架构训练
python .\train_model.py --model-arch stgnn

# 仅评估（跳过训练，验证当前最佳模型）
python .\train_model.py --eval-only

# 二阶段流水线：残差训练 → 蒸馏 → 学生模型
python .\run_two_stage.py --groups starlink oneweb --distill-out data\distilled.parquet

# 星座批量预测（离线）
python .\predict_constellation.py --groups starlink --max-sats 50 --output results/starlink_50.parquet

# 三维可视化（预测对比）
python .\visualize_orbit.py --satellite-ids STARLINK-34944 --predict --output orbit.html

# 检查 HPOP 后端可用性
python -c "from hpop_propagator import check_hpop_backends; print(check_hpop_backends())"
```

本地 TLE 预报结果中的 `reference_source=sgp4_absolute` 表示 CLI 的 RMS 是“模型预报与 SGP4 基线之差”，不是相对真实轨道的精度。科学评估必须在相同 UTC 时间戳上另取 GMAT 数值轨道或（优先）独立 POD/OEM/SP3/CPF 星历，并单独比较“模型对参考”与“SGP4 对参考”。

`compare_baselines.py` 只接受共享 v3 数据合同且以 `--full-horizon-only` 训练的检查点。统计基线只使用训练卫星和因果 SGP4 历史；评估输出全局、预测前缀、逐预测步、逐星座及逐卫星的位置/速度 3D RMS、MAE、P95、相对 SGP4 技能分数，以及数据、TLE、筛选清单和检查点 SHA-256。负技能分数表示该方法比不修正的 SGP4 更差。当前受控实验结果和限制见 [`BENCHMARKS.md`](BENCHMARKS.md)。

默认 `DETERMINISTIC_TRAINING=True` 时，CUDA 关闭 flash/memory-efficient SDPA 并使用 math SDPA，以换取可重复训练；checkpoint 会记录随机种子、cuDNN、matmul precision 和实际 SDPA 后端。仅在明确接受不可逐位复现时才关闭该选项以追求速度。

## 系统架构

| 组件 | 文件 | 关键类/函数 |
|------|------|------------|
| **TLE 与传播** | `data_acquisition.py` | `CelestrakClient`（异步），按星座配置超时 |
| | `data_preprocessing.py` | `DataPreprocessor.tle_to_eci_sequence()` - 生成 `sgp4_positions`，可选 `hpop_positions` |
| | `hpop_propagator.py` | `PoliastroBackend`、`SimplifiedHPOPBackend` - poliastro 不可用时自动回退 |
| **图与数据集** | `graph_construction.py` | 策略模式：`OrbitalPlaneStrategy`、`DistanceStrategy`、`KNNStrategy`、`HybridStrategy` |
| | `dataset.py` | `SatelliteDataset`（残差/绝对模式），`collate_fn` 批处理约定 |
| **模型与训练** | `model_architecture.py` | `OrbitalTransformer`（默认推荐）、`SatelliteSTGNN`（旧版兼容），通过 `config.MODEL_ARCHITECTURE` 切换 |
| | `training.py` | `SatelliteTrainer` - 混合精度、梯度累积、物理约束损失 |
| **入口脚本** | `train_model.py` | `async prepare_data()`，处理 TLE→ECI→数据集流水线（含缓存） |
| | `start_training.py` | 交互式训练器，包含环境检查 |
| | `run_two_stage.py` | 自动化：残差训练 → 蒸馏 → 学生模型 |
| **推理服务** | `prediction_service.py` | `SatellitePredictionService` - 教师推理 + 蒸馏 |
| | `predict_constellation.py` | `ConstellationPredictor` - 批量离线预测、指标聚合 |
| **空间天气** | `feature_engineering.py` | F10.7/Ap 指数缓存（CSV 存于 `data/`），广播至图特征 |

## 关键配置（config.py）

### 导入约定
始终使用 `from config import config, logger`（单例模式）；禁止硬编码常量。

### 残差学习控制

| 参数 | 说明 |
|------|------|
| `RESIDUAL_LEARNING` | 布尔值，启用残差模式（需存在基线数据） |
| `TASK_MODE` | 默认 `tle_only`；仅允许使用预测起点可获得的数据 |
| `MODEL_INPUT_MODE` | 默认 `sgp4_absolute`；未来目标仍可为数值传播器−SGP4 残差 |

输入与监督目标是两个独立合同。`tle_only` 残差模型读取 SGP4 绝对历史并预测未来残差；`residual_history` 仅适用于已有跟踪/数值历史的 `tracking_assisted` 任务。旧残差检查点若没有 `input_mode`，按 `residual_history` 解释；在线数据只有 SGP4 时会明确拒绝全零伪残差输入。

### 归一化（Scale 类）

| 模式 | 位置尺度 | 速度尺度 |
|------|---------|---------|
| 残差模式 | `POS_RESIDUAL_STD` = 20 km | `VEL_RESIDUAL_STD` = 0.02 km/s |
| 绝对模式 | `POS_LEO_MEAN` = 7000 km | `VEL_LEO_MEAN` = 7.5 km/s |

**重要**：归一化状态在数据集初始化时**锁定**，避免动态配置变化导致的问题。

### 图/模型调优

| 参数 | 可选值 | 默认 |
|------|--------|------|
| `MODEL_ARCHITECTURE` | 'orbital_transformer', 'stgnn' | 'orbital_transformer' |
| `MODEL_CONV_TYPE` | 'GAT', 'GATv2', 'GCN', 'SAGE', 'GIN' | 'GAT' |
| `GRAPH_STRATEGY` | 'hybrid', 'orbital_plane', 'distance', 'knn' | 'hybrid' |
| `LOW_MEMORY_PRESET` | 布尔值 | False |
| `MAX_NODES_TRAIN/VAL` | 整数 | - |

### OrbitalTransformer 专有配置

| 参数 | 说明 | 默认 |
|------|------|------|
| `OT_ATTN_HEADS` | 时间注意力头数 | 8 |
| `OT_DECODER_LAYERS` | DMS 解码器层数 | 2 |
| `OT_FF_MULT` | FFN 扩展倍数 | 2.0 |
| `OT_USE_NODE_EMBEDDING` | 启用可学习节点嵌入 | True |
| `OT_ORBITAL_PERIOD_MIN` | 轨道周期（分钟，LEO） | 92.0 |

### 损失函数调优

| 参数 | 说明 |
|------|------|
| `PHYSICS_LOSS_WEIGHT` | 物理约束（能量/角动量守恒）权重 |
| `MANEUVER_LOSS_WEIGHT` | 机动检测损失权重 |
| `POSITION_LOSS_WEIGHT` | 位置预测优先权重 |
| `USE_HUBER_LOSS` / `HUBER_DELTA` | Huber 损失（抗异常值） |

## 项目特有模式

### 异步边界
- `train_model.py` 中的 `prepare_data()` 是异步函数，封装了 `CelestrakClient.fetch_tle_by_group()`（aiohttp）
- 入口点使用 `asyncio.run()` 从同步上下文调用异步函数
- 示例：`asyncio.run(prepare_data(groups=['starlink'], max_sats=1000))`

### 数据集约定与残差模式
- `SatelliteDataset.__init__()` 自动检测列：`sgp4_positions` + `sgp4_velocities`（基线），`hpop_positions` + `hpop_velocities`（可选）
- `data_representation` 描述监督目标；`input_mode` 独立描述历史输入，默认 `sgp4_absolute`
- 图拓扑和边特征从 `sgp4_positions` 构建，避免把未来数值标签泄漏到模型输入
- 归一化状态在**初始化时锁定**，防止配置漂移
- SGP4 输入使用 LEO 绝对尺度，残差目标使用仅由训练子集拟合的残差尺度
- 返回字典包含 `input_features`、`target_features`、图序列和节点掩码；DataLoader 必须使用 `collate_fn`

### 图构建（策略模式）
- 所有策略继承 `GraphBuilderStrategy.build_edges()` → 返回边对和属性
- 边属性按策略计算：如 `OrbitalPlaneStrategy` 使用环形拓扑，`DistanceStrategy` 使用位置差
- `SatelliteGraphBuilder` 持有运行时卫星元数据；策略无状态且可复用
- 可插拔设计：新策略只需继承并在 `SatelliteGraphBuilder.__init__` 中注册

### 数据序列化
- 缓存格式：Feather（二进制，比 JSON 快约 10 倍）
- JSON 回退：导出前将 numpy 数组转换为 `ndarray.tolist()`
- 数组形状保持：Feather 存储形状；JSON 加载时需显式 reshape
- 示例：`train_model.py` 中的 `_array_from_feather()` 处理 1D→[T,3] reshape

### 蒸馏流水线（run_two_stage.py）
1. **阶段 1**：残差模式训练教师模型（学习已验证标签源相对 SGP4 的差异）
2. **阶段 2**：只用显式 `sgp4_*` 历史输入教师模型，以绝对模式收集预测
3. **阶段 3**：用（历史 + 教师预测）对训练学生模型

**关键**：教师服务的公共输出已经是绝对 km/km/s 状态；蒸馏和可视化不得再次叠加 SGP4。

### 日志与调试
- 所有状态消息使用 `logger`（来自 config.py），而非 `print()`
- 日志常用标签：`🚀`（启动）、`⚠️`（警告）、`✅`（成功）
- 启用调试日志：在 start_training.py 导入前设置 `logging.DEBUG` 级别

## 外部依赖与集成点

| 依赖 | 说明 |
|------|------|
| **Celestrak API** | TLE 数据源，有速率限制；异步请求，按星座配置超时（默认 30s，Starlink 120s） |
| **HPOP 传播** | Poliastro（快，如可用）→ 回退到基于 scipy 的 `SimplifiedHPOPBackend`（慢但可移植） |
| **PyTorch Geometric** | 图层必需（GATConv、SAGEConv、GINConv）；版本不匹配可能导致 edge_dim 处理问题 |
| **SGP4** | 基线传播（python-sgp4 库）；非可选 |
| **空间天气数据** | F10.7/Ap 本地缓存于 `data/` 目录（CSV）；缺失时从 NOAA 获取 |

## 常见故障与修复

| 故障现象 | 原因 | 修复方案 |
|---------|------|---------|
| HPOP 积分超时/内存不足 | 星座过大或传播时间跨度过长 | 切换 `HPOP_BACKEND='simplified'` 或减少 `PROPAGATION_SPAN_DAYS` |
| 训练时 GPU OOM | 批次/模型过大 | 启用 `LOW_MEMORY_PRESET=True`，减小批次大小，增加 `GRAD_ACC_STEPS` |
| "positions ≈ sgp4_positions"（零残差） | 训练数据无 HPOP 真值 | `BASELINE_SAFETY_CHECK` 自动回退绝对模式；检查数据源 |
| 图构建崩溃 | 坐标缺失/格式错误 | 在图构建前验证 `tle_to_eci_sequence()` 输出 |
| Celestrak 获取超时 | 网络慢或星座过大 | 增加 `CelestrakClient` 超时（见 `TIMEOUT_CONFIG`）或使用本地 TLE 文件 |
| 边属性与卷积层不对齐 | 训练中途改变了 `EDGE_ATTR_DIM` | 重新运行 `graph_construction.get_edge_attr_dim()` 并从头训练 |

## 低内存环境配置（8GB GPU）

```python
# config.py
LOW_MEMORY_PRESET = True
HIDDEN_DIM = 96
NUM_LAYERS = 3
USE_TRANSFORMER = False
GRAD_ACC_STEPS = 4
BATCH_SIZE = 2
MAX_NODES_TRAIN = 800
```

## 训练与推理模式速查

| 任务 | 输入合同 | 目标 | 部署要求 |
|------|----------|------|----------|
| TLE-only 残差代理 | `sgp4_absolute` | 数值/精密−SGP4 | TLE、同版本 SGP4、匹配的检查点合同 |
| 跟踪辅助残差 | `residual_history` | 未来残差 | 必须提供真实观测/数值历史，不能用零残差代替 |
| 绝对训练 | `target_absolute` | 绝对 ECI | 输入源、坐标系和时间尺度须与检查点一致 |
| 蒸馏后绝对 | `sgp4_absolute` 历史 | 教师绝对轨迹 | 学生检查点须携带蒸馏合同与尺度 |

## 性能优化

### 混合精度与梯度累积
```powershell
python train_model.py --amp --grad-acc-steps 4 --batch-size 8
python train_absolute.py --amp --grad-acc-steps 4
python train_student.py --amp --grad-acc-steps 2
```
自动侦测 GPU；CPU 下禁用 AMP。梯度累积放大有效批次以提升稳定性。

### 小模型模式（快速实验 / 部署）
```powershell
python train_model.py --small-model --amp --batch-size 4
```
或在 `config.py` 中配置：
```python
config.USE_SMALL_MODEL = True
config.SMALL_MODEL_DIM = 64
```

### FAISS ANN 加速（≥1000 节点）
```powershell
pip install faiss-cpu
```
配置：
```python
config.USE_FAISS_ANN = True
config.FAISS_THRESHOLD = 1000
config.FAISS_K = 10
```
未安装或失败时自动回退 `scipy.cKDTree`。

## 轨道三维可视化

使用 `visualize_orbit.py` 绘制"实际轨道（SGP4 传播）"与"模型预测轨道"的三维对比图。

```powershell
# 基础可视化
python .\visualize_orbit.py --satellite-ids STARLINK-34944 --predict --output orbit.html

# 多步滚动预测（6 小时）
python .\visualize_orbit.py --satellite-ids STARLINK-34944 --predict --extend-prediction --rollout-hours 6 --output orbit_6h.html

# 标记回退点
python .\visualize_orbit.py --satellite-ids STARLINK-34944 --predict --extend-prediction --rollout-steps 200 --mark-fallback --output orbit_marked.html

# 显示全时长真实轨道
python .\visualize_orbit.py --satellite-ids STARLINK-34944 --predict --full-actual --output orbit_full.html
```

**时间换算**：
- 单步预测时间间隔：`Δt = config.TIME_STEP_HOURS`（小时）
- 预测总时长：`T = 预测步数 × Δt`

## 项目结构

```
sgp4-fix/
├── config.py                    # 中心化配置
├── data_acquisition.py          # TLE 数据获取（异步）
├── data_preprocessing.py        # TLE→ECI 转换
├── graph_construction.py        # 图构建策略
├── dataset.py                   # PyTorch 数据集
├── model_architecture.py        # OrbitalTransformer + 旧版 STGNN
├── training.py                  # 训练器
├── train_model.py               # 训练主入口
├── start_training.py            # 交互式启动
├── run_two_stage.py             # 二阶段蒸馏
├── prediction_service.py        # 推理/蒸馏服务
├── predict_constellation.py     # 星座批量预测
├── visualize_orbit.py           # 三维可视化
├── feature_engineering.py       # 空间天气特征
├── hpop_propagator.py           # HPOP 传播后端
├── physics_constraints.py       # 物理约束损失
├── models/                      # 本地模型权重（不入库）
├── requirements.txt             # 核心与测试依赖
├── requirements-optional.txt    # 可选传播/加速依赖
├── data/                        # 本地数据缓存（不入库）
├── checkpoints/                 # 训练检查点（不入库）
└── logs/                        # 运行日志（不入库）
```

## 参考文档

| 文档 | 说明 |
|------|------|
| `training_flow.md` | 训练/蒸馏流程详解 |
| `CONSTELLATION_PREDICTION_GUIDE.md` | 星座预测指南 |
| `ORBIT_GENERATION_GUIDE.md` | 轨道生成指南 |
| `ANIMATION_GUIDE.md` | 动画可视化指南 |
| `BENCHMARKS.md` | 固定数据、多基线实验结果与科学限制 |

## 许可证

MIT License

## GMAT R2026a numerical propagation

The optional local R2026a console backend, MSISE-00 support, bundled-data audit, scientific limitations, and explicit experiment flags are documented in [`GMAT_INTEGRATION.md`](GMAT_INTEGRATION.md). GMAT is never selected by `HPOP_BACKEND='auto'`, and TLE-seeded output is not treated as precision truth by default.

For a reproducible local multi-constellation experiment, first select a
hash-verified subset, then freeze processed labels before training any model:

```powershell
python .\prepare_tle_benchmark.py --snapshot tle_archive\celestrak\20260809T020346Z --groups oneweb iridium-NEXT globalstar orbcomm kuiper qianfan hulianwang --per-group 3 --start-time-utc 2026-08-09T02:15:00Z --max-tle-age-hours 72 --output-tle results\benchmark\selected.tle --output-manifest results\benchmark\selection.json
python .\train_model.py --tle-file results\benchmark\selected.tle --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels --start-time-utc 2026-08-09T02:15:00Z --total-hours 6 --time-step-hours 0.1 --prepare-only --processed-output results\benchmark\processed.json
python .\train_model.py --data-file results\benchmark\processed.json --hpop-backend gmat --allow-gmat-tle-experiment --allow-experimental-numerical-labels --seq-len 6 --pred-len 18 --full-horizon-only --split-group-column constellation_id --small-model --no-amp --output-model results\benchmark\transformer.pth
```

`prepare_tle_benchmark.py` verifies the snapshot manifest and source-file
hashes, filters stale TLEs, chooses a median-altitude shell, and maximizes RAAN
separation. Names are emitted as `group::satellite`; preprocessing preserves
the prefix as `constellation_id`, allowing a satellite-disjoint 2/1 split per
three-spacecraft group. The current 21-spacecraft result did not beat SGP4 over
the complete 108-minute horizon; see [`BENCHMARKS.md`](BENCHMARKS.md).

## Repository assets

Model checkpoints, downloaded GMAT distributions, virtual environments, TLE/data caches, training outputs, logs, prediction results, generated HTML reports, and local agent instructions are intentionally excluded from Git. After cloning, place compatible model weights under `models/` when inference is needed, and install GMAT R2026a separately at `gmat-win-R2026a/` when using the numerical backend; see [`GMAT_INTEGRATION.md`](GMAT_INTEGRATION.md).
