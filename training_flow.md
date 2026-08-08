## 卫星轨道模型训练/蒸馏/部署流程

> 建议在 PowerShell 中运行以下命令；如无特殊说明，脚本默认使用当前 `config.py` 的参数。

---

### 0. 依赖与配置

1. 安装依赖：`pip install -r requirements.txt`（需包含 PyTorch、PyG、torch-geometric 等）。
2. 核心配置项位于 `config.py`：
   - `MODEL_ARCHITECTURE`：模型架构选择（`'orbital_transformer'` 默认推荐，`'stgnn'` 旧版兼容）。
   - `INCLUDE_SPACE_WEATHER_FEATURES` / `SPACE_WEATHER_FEATURES`：选择是否拼接 F10.7、Ap 等空间天气指标。
   - `SOTA_TEACHER_MODEL_PATHS`：教师模型 checkpoint 候选列表（按顺序查找）。
   - `DISTILLED_OUTPUT_PATH` / `DISTILLED_OUTPUT_FORMAT`：蒸馏数据输出路径与格式。
   - `STUDENT_*`：学生模型训练/部署的默认参数（学习率、隐层维度、QAT 步数等）。
3. 数据来源：可在线拉取 Celestrak TLE，也可通过 `--tle-file <path>` 读取本地文件。

---

### 1. 教师模型训练（`start_training.py` / `train_model.py`）

教师模型负责完整 SOTA 推理（含 PyG 图、物理约束、空间天气特征），后续蒸馏依赖其输出。

#### 1.1 交互式流程

```powershell
python start_training.py
```

流程步骤：

1. 环境自检、创建日志与模型目录。
2. `interactive_config()`：选择「标准/低显存/自定义」预设，可动态调整 `config`。
3. `get_training_mode()`：支持 full / quick / resume / data_only / eval_only / two_stage。
4. 确认后调用 `train_model.py`，并在 `models/`、`checkpoints/` 写入训练结果。

#### 1.2 直接脚本

```powershell
python train_model.py `
  --groups starlink oneweb `
  --max-epochs 200
```

模型架构选择（默认 OrbitalTransformer）：

```powershell
# 使用默认 OrbitalTransformer
python train_model.py --groups starlink --max-epochs 200

# 使用旧版 STGNN
python train_model.py --model-arch stgnn --groups starlink --max-epochs 200
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--model-arch` | 模型架构: `orbital_transformer`（推荐）或 `stgnn`（旧版） |
| `--groups` | Celestrak 分组（可多选） |
| `--tle-file` | 使用本地 TLE 覆盖在线拉取 |
| `--max-sats` | 限制卫星数量 |
| `--max-epochs` | 训练轮数（默认 `config.MAX_EPOCHS`） |
| `--no-hpop` | 禁用 HPOP，强制绝对模式（SGP4-only） |
| `--eval-only` | 只评估 `models/best_model*.pth` |

> 训练完成后，请确保教师模型路径加入 `SOTA_TEACHER_MODEL_PATHS`，供蒸馏脚本自动加载。
> 残差/绝对模式会在 `train_model.py` 内部根据数据自动判定；如需强制绝对模式，使用 `--no-hpop`。

---

### 2. 蒸馏数据生成（`distill_generate.py`）

该脚本读取 TLE → 构建 `SatelliteDataset` → 使用 `prediction_service.SatellitePredictionService` 推理教师模型 → 合并历史 SGP4 + 教师预测 → 输出 Parquet/CSV。

```powershell
python distill_generate.py `
  --groups starlink oneweb `
  --teacher-checkpoint models/sota_teacher_phase3.pth `
  --out data/distilled_sota.parquet `
  --format parquet `
  --horizon 24
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--teacher-checkpoint` | `SOTA_TEACHER_MODEL_PATHS` | 可多次指定，按顺序尝试加载 |
| `--device` | 自动检测 | 指定 CPU / CUDA |
| `--horizon` | `config.PRED_LEN` | 预测时间步 |
| `--out` / `--format` | `DISTILLED_OUTPUT_*` | 蒸馏数据输出配置 |

> 历史段（`is_prediction=False`）保留 SGP4 基线，预测段（`True`）写入教师模型输出，便于学生模型一次性学习绝对轨道。

---

### 3. 二阶段流水线（`run_two_stage.py`）

自动串联教师训练 → 蒸馏数据生成 → 学生训练，可根据已有结果自由跳过任意阶段。

```powershell
python run_two_stage.py `
  --groups starlink oneweb `
  --distill-out data/distilled_sota.parquet `
  --teacher-checkpoint models/sota_teacher_phase3.pth `
  --stage1-epochs 200 `
  --stage2-epochs 80
```

| 参数 | 说明 |
| --- | --- |
| `--skip-stage1` / `--skip-distill` / `--skip-stage2` | 已有输出时跳过对应阶段 |
| `--teacher-checkpoint` / `--teacher-device` | 透传给 `distill_generate.py` |
| `--stage1-residual` | `auto` / `true` / `false`；`false` 会在阶段1传入 `--no-hpop` |

阶段说明：

1. **阶段 1**：调用 `train_model.py`；若跳过，请确保 `SOTA_TEACHER_MODEL_PATHS` 指向可用 checkpoint。
2. **阶段 2**：运行 `distill_generate.py`；若跳过，会检查 `--distill-out` 文件是否存在。
3. **阶段 3**：调用 `train_student.py`，在蒸馏数据上训练轻量学生模型。

---

### 4. 学生模型训练（`train_student.py`）

```powershell
python train_student.py `
  --distill-file data/distilled_sota.parquet `
  --epochs 80 `
  --hidden-dim 96 `
  --cluster-parts 16
```

流程概览：

1. `DistilledSotaDataset` 解析蒸馏文件，拆分 `[SEQ_LEN, PRED_LEN]` 序列并构造 PyG `Data`。
2. `ClusterData` + `ClusterLoader` 把整图切分成簇，提升吞吐。
3. `LightweightStudentSTGNN` 利用历史展开 + 多层 GCN + DMS 输出，拟合教师给出的绝对轨迹。
4. 最优模型默认保存在 `config.STUDENT_MODEL_PATH`。

如需部署级压缩，可执行 `deploy_student.py` 进行 QAT/Torch.compile 实验：

```powershell
python deploy_student.py `
  --student-checkpoint models/student_model.pth `
  --qat-steps 50 `
  --tensorrt
```

> 目前 PyG `Data` 与 Torch-TensorRT 尚未完全适配，脚本会在不满足条件时友好提示并跳过编译。

---

### 5. 常见排查

| 现象 | 处理建议 |
| --- | --- |
| `SatellitePredictionService` 找不到教师模型 | 检查 `SOTA_TEACHER_MODEL_PATHS`/`--teacher-checkpoint` 是否指向存在文件 |
| 蒸馏文件为空或列缺失 | 确认 `distill_generate.py` 使用的 `SEQ_LEN` / `PRED_LEN` 与当前 `config` 一致，日志会输出 `len(distill_df)` |
| 学生训练阶段样本不足 | 蒸馏数据需包含 ≥ `SEQ_LEN + PRED_LEN` 时间步；必要时减小 `config.SEQ_LEN/PRED_LEN` 或重生成更长 horizon |
| Windows DataLoader 报错 | 所有 DataLoader 默认 `num_workers=0`；若需并行请在 Linux 环境中修改 |

---

如需进一步自定义（不同学生结构、定制 QAT/TensorRT 流程等），可参考 `advice_2.txt` 中的阶段 6 建议，并在 `student_model.py`、`deploy_student.py` 基础上扩展。欢迎在本文件末尾补充新的测试命令或经验。
