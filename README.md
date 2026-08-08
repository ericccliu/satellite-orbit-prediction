# 卫星轨道预测系统

## 项目概述

基于**时空图神经网络**的 LEO 卫星轨道预测系统，支持两种模型架构。

**核心原理**：系统学习 SGP4 基线与 HPOP 高精度传播之间的**残差修正量**，推理时通过 `预测 = SGP4 + 模型(残差修正) ≈ HPOP 精度`。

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
| `BASELINE_SAFETY_CHECK` | 自动检测 positions ≈ sgp4_positions（< 1mm）时回退为绝对模式 |

数据集自动根据可用列和 `RESIDUAL_LEARNING` 切换数据表示模式。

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
- `data_representation` 字段：存在基线且 `RESIDUAL_LEARNING=True` 时为 'residual'，否则为 'absolute'
- 归一化状态在**初始化时锁定**，防止配置漂移
- 返回：`(features, targets, edge_index, edge_attr)` - DataLoader 必须使用 `collate_fn` 进行批处理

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
1. **阶段 1**：残差模式训练教师模型（学习 HPOP 修正）
2. **阶段 2**：生成蒸馏数据 - 将历史输入教师模型，以绝对模式收集预测
3. **阶段 3**：用（历史 + 教师预测）对训练学生模型

**关键**：教师推理时使用 `INFERENCE_OUTPUT_MODE='absolute'` 在蒸馏期间自动叠加基线。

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

| 训练模式 | `RESIDUAL_LEARNING` | `INFERENCE_OUTPUT_MODE` | 推理行为 |
|---------|---------------------|------------------------|---------|
| 残差训练 | `True` | `'absolute'` | 输出 = SGP4 基线 + 模型残差 |
| 残差训练 | `True` | `'residual'` | 仅输出残差（诊断用） |
| 绝对训练 | `False` | `'absolute'` | 直接输出绝对 ECI |
| 蒸馏后绝对 | `False` | `'absolute'` | 部署友好（脱离 SGP4） |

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
└── .github/
    └── copilot-instructions.md  # AI 代理指南
```

## 参考文档

| 文档 | 说明 |
|------|------|
| `training_flow.md` | 训练/蒸馏流程详解 |
| `CONSTELLATION_PREDICTION_GUIDE.md` | 星座预测指南 |
| `ORBIT_GENERATION_GUIDE.md` | 轨道生成指南 |
| `ANIMATION_GUIDE.md` | 动画可视化指南 |
| `.github/copilot-instructions.md` | AI 代理指南 |

## 许可证

MIT License

## GMAT R2026a numerical propagation

The optional local R2026a console backend, MSISE-00 support, bundled-data audit, scientific limitations, and explicit experiment flags are documented in [`GMAT_INTEGRATION.md`](GMAT_INTEGRATION.md). GMAT is never selected by `HPOP_BACKEND='auto'`, and TLE-seeded output is not treated as precision truth by default.

## Repository assets

Model checkpoints, downloaded GMAT distributions, virtual environments, TLE/data caches, training outputs, logs, prediction results, generated HTML reports, and local agent instructions are intentionally excluded from Git. After cloning, place compatible model weights under `models/` when inference is needed, and install GMAT R2026a separately at `gmat-win-R2026a/` when using the numerical backend; see [`GMAT_INTEGRATION.md`](GMAT_INTEGRATION.md).
