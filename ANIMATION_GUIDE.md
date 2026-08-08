# 轨道动画可视化指南

## 概述

`animate_orbits.py` 基于生成的轨道数据创建交互式 3D 动画，支持多种可视化模式和导出格式。

## 核心功能

### 1. **基础轨道动画**
- ✅ 3D 交互式动画（Plotly HTML）
- ✅ 多卫星同步演示
- ✅ 可调帧率和播放速度
- ✅ 轨迹历史显示

### 2. **高级可视化**
- ✅ 速度矢量显示
- ✅ SGP4 基线对比
- ✅ 自定义相机视角
- ✅ 动态时间标签

### 3. **对比动画（规划中）**
- 🚧 真实轨道 vs 预测轨道
- 🚧 误差热图叠加
- 🚧 多模型对比

## 快速开始

### 前置条件

确保已安装 Plotly（如未安装）：
```powershell
pip install plotly kaleido
```

### 基础用法

```powershell
# 1. 生成小规模测试动画（10 颗卫星）
python animate_orbits.py data/starlink_72h.feather --max-sats 10 --output animations/test_10.html

# 2. 在浏览器中打开
# Windows: start animations/test_10.html
# 或直接双击文件
```

### 常用场景

#### 场景 1: 演示单颗卫星轨道

```powershell
# 详细显示，包含速度矢量和 SGP4 基线
python animate_orbits.py data/starlink_72h.feather ^
    --satellite-ids STARLINK-1209 ^
    --show-velocity ^
    --show-sgp4 ^
    --trail-length 30 ^
    --fps 15 ^
    --output animations/single_detailed.html
```

**预期效果**：
- 红点：当前位置
- 蓝色曲线：轨迹历史（30 步）
- 黄色箭头：速度矢量
- 橙色菱形：SGP4 基线位置

#### 场景 2: 星座全景动画

```powershell
# 随机选择 50 颗卫星，快速播放
python animate_orbits.py data/starlink_72h.feather ^
    --max-sats 50 ^
    --speed 2.0 ^
    --fps 20 ^
    --trail-length 15 ^
    --output animations/constellation_50.html
```

**适用于**：演示星座覆盖范围、轨道分布

#### 场景 3: 高精度科学可视化

```powershell
# 指定多颗卫星，高帧率，长轨迹
python animate_orbits.py data/starlink_72h.feather ^
    --satellite-ids STARLINK-1209 STARLINK-1234 STARLINK-5678 ^
    --fps 30 ^
    --trail-length 50 ^
    --show-velocity ^
    --camera follow ^
    --output animations/science_demo.html
```

#### 场景 4: 轻量级快速预览

```powershell
# 仅 3 颗卫星，不显示地球和轨迹
python animate_orbits.py data/starlink_72h.feather ^
    --max-sats 3 ^
    --no-trail ^
    --no-earth ^
    --speed 5.0 ^
    --output animations/quick_preview.html
```

## 参数详解

### 必需参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `data_file` | 轨道数据文件路径 | `data/starlink_72h.feather` |

### 卫星筛选

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--satellite-ids` | 指定卫星 ID（多个） | 全部 |
| `--max-sats` | 最大卫星数量（随机采样） | 全部 |

### 动画控制

| 参数 | 说明 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `--fps` | 帧率（帧/秒） | 10 | 演示:10, 科学:20-30 |
| `--speed` | 播放速度倍数 | 1.0 | 快速预览:3.0-5.0 |
| `--trail-length` | 轨迹历史长度（步） | 10 | 短期:5-10, 长期:20-50 |

### 可视化选项

| 参数 | 说明 | 默认 | 用途 |
|------|------|------|------|
| 2025-11-18 | 新增 animate_orbits.py | Plotly 动画生成工具 |
| 2025-11-18 | 新增 Three.js 方案 | WebGL 超大规模动画支持 |
| `--no-earth` | 不显示地球 | 显示 | 聚焦轨道本身 |
## WebGL / Three.js 高性能方案
| `--show-velocity` | 显示速度矢量 | 不显示 | 分析动力学 |
当卫星数量超过 ~500 时，Plotly 前端在 CPU 上更新几何会开始卡顿。新版提供三步式 Three.js 流程，利用 GPU 批量绘制 2000+ 节点。
| `--show-sgp4` | 显示 SGP4 基线 | 不显示 | 验证数据质量 |
### 1. 导出 WebGL 数据

```powershell
# 导出 positions.bin + orbit_metadata.json
python export_orbits_threejs.py data/starlink_72h.feather --max-sats 2000 --sample-step 2 --output-dir webviz/starlink
### 相机模式
# 指定卫星 ID & 无降采样
python export_orbits_threejs.py data/starlink_72h.feather --satellite-ids STARLINK-1209 STARLINK-1234 --output-dir webviz/pair
```

参数说明：
| 模式 | 说明 | 适用场景 |
| 参数 | 作用 |
|------|------|
| `--max-sats` | 限制导出卫星数量，避免 GPU 过载 |
| `--sample-step` | 时间降采样，值越大帧越少（例如 2 表示每隔 1 帧保留一帧） |
| `--satellite-ids` | 精确挑选卫星 |
|------|------|---------|
输出目录结构：
| `auto` | 自动视角（默认） | 通用场景 |
```
webviz/starlink/
    ├─ positions.bin         # Float32 原始位置数组，形状 [T, N, 3]
    └─ orbit_metadata.json   # 元信息（卫星列表、时间步等）
```
| `follow` | 跟随模式（侧视） | 轨道细节观察 |
### 2. Three.js 纯前端播放器
| `fixed` | 固定俯视 | 星座分布展示 |
- 文件：`threejs_orbit_viewer.html`
- 使用方式：将 HTML 与导出的 `positions.bin` / `orbit_metadata.json` 放在同一目录，通过本地静态服务器打开

```powershell
# PowerShell 启动静态服务器示例（Python）
cd webviz/starlink
python -m http.server 8000
# 浏览器访问 http://localhost:8000/threejs_orbit_viewer.html
```
## 输出文件说明
关键性能优化：

- WebGL `THREE.Points` + `BufferGeometry` → 单帧更新仅复制 Float32Array (O(N))
- 纯 GPU 绘制，2000+ 节点流畅 (>60fps)
- 支持播放/暂停、时间轴拖拽、速度调节
### HTML 交互式动画
### 3. 整体对比

| 方案 | 优点 | 局限 |
|------|------|------|
| Plotly (animate_orbits.py) | 快速生成交互式 HTML，适合小规模分析 | >500 节点性能下降，CPU 渲染 |
| Three.js (threejs_orbit_viewer.html) | GPU 加速，海量卫星流畅；可扩展 WebGL 效果 | 需通过静态服务器访问；前期需要导出二进制数据 |
**文件**: `orbit_animation.html`

**特性**:
- ✅ 播放/暂停控制
- ✅ 时间轴滑块
- ✅ 3D 旋转/缩放
- ✅ 鼠标悬停查看坐标
- ✅ 图例切换

**浏览器兼容**: Chrome/Edge/Firefox（推荐 Chrome）

### 文件大小估算

| 卫星数量 | 时间步 | 轨迹长度 | 预估大小 |
|---------|--------|---------|---------|
| 1 | 100 | 10 | ~500 KB |
| 10 | 100 | 10 | ~2 MB |
| 50 | 100 | 20 | ~10 MB |
| 100 | 200 | 30 | ~30 MB |

**优化建议**：
- 减少 `--trail-length`（轨迹越短文件越小）
- 增大 `--speed`（跳帧减少总帧数）
- 使用 `--no-earth`（移除地球模型）

## 高级用法

### 批量生成动画

```powershell
# PowerShell 脚本：为每颗卫星生成单独动画
$satellites = @("STARLINK-1209", "STARLINK-1234", "STARLINK-5678")
foreach ($sat in $satellites) {
    python animate_orbits.py data/starlink_72h.feather `
        --satellite-ids $sat `
        --show-velocity `
        --show-sgp4 `
        --output "animations/$sat.html"
}
```

### 对比不同时间步长的数据

```powershell
# 生成高分辨率数据动画
python animate_orbits.py data/starlink_dense.feather --max-sats 5 --fps 30 --output animations/dense.html

# 生成低分辨率数据动画
python animate_orbits.py data/starlink_sparse.feather --max-sats 5 --fps 10 --output animations/sparse.html
```

### 自定义颜色和样式（需修改代码）

在 `animate_orbits.py` 中修改：

```python
# 第 198 行：修改当前位置颜色
marker=dict(size=6, color='lime')  # 原来是 'red'

# 第 213 行：修改轨迹颜色
line=dict(width=2, color='rgba(255, 215, 0, 0.8)')  # 金色轨迹
```

## 故障排查

### 问题 1: 动画卡顿

**症状**: HTML 文件打开后播放不流畅

**原因**: 卫星数量太多或轨迹太长

**解决**:
```powershell
# 减少卫星数量
--max-sats 10

# 缩短轨迹
--trail-length 5

# 增大播放速度（减少帧数）
--speed 3.0
```

### 问题 2: 文件过大无法加载

**症状**: 浏览器崩溃或加载时间过长

**解决**:
```powershell
# 极简模式
python animate_orbits.py data/starlink_72h.feather ^
    --max-sats 5 ^
    --no-trail ^
    --no-earth ^
    --speed 10.0 ^
    --output animations/minimal.html
```

### 问题 3: 速度矢量不显示

**原因**: 数据中缺少 `velocities` 列

**验证**:
```python
import pandas as pd
df = pd.read_feather('data/starlink_72h.feather')
print('velocities' in df.columns)
```

**解决**: 重新生成数据时确保包含速度信息

### 问题 4: SGP4 基线不显示

**原因**: 数据中缺少 `sgp4_positions` 列（非残差模式生成的数据可能没有）

**验证**: 同上

**解决**: 使用 `generate_orbit_data.py` 重新生成数据（自动包含 SGP4 基线）

## 性能优化

### 推荐配置矩阵

| 用途 | 卫星数 | FPS | 轨迹长度 | 速度倍数 | 预估大小 |
|------|-------|-----|---------|---------|---------|
| 快速预览 | 3-5 | 10 | 5 | 5.0 | <1 MB |
| 演示报告 | 10-20 | 15 | 10 | 2.0 | 2-5 MB |
| 科学分析 | 5-10 | 20 | 30 | 1.0 | 5-10 MB |
| 论文配图 | 1-3 | 30 | 50 | 1.0 | 3-5 MB |

### 内存占用估算

```
内存占用 ≈ 卫星数 × 时间步 × (轨迹长度 + 基础开销)
```

**示例**：
- 10 颗卫星 × 100 步 × (20 轨迹 + 10) ≈ 30,000 点 → ~50 MB 内存

## 与其他工具集成

### 1. 与 `generate_orbit_data.py` 联动

```powershell
# 完整流程：生成数据 → 创建动画
python generate_orbit_data.py --groups starlink --max-sats 20 --output data/demo.feather
python animate_orbits.py data/demo.feather --max-sats 10 --output animations/demo.html
```

### 2. 与 `predict_constellation.py` 联动（待开发）

```powershell
# 预测 → 对比动画
python predict_constellation.py --groups starlink --max-sats 10 --output results/pred.parquet
python animate_orbits.py data/starlink_72h.feather --compare results/pred.parquet --output animations/comparison.html
```

### 3. 与 `visualize_orbit.py` 对比

| 工具 | 用途 | 输出 | 特点 |
|------|------|------|------|
| `visualize_orbit.py` | 静态轨道对比 | HTML（静态 3D） | 误差分析、多模型对比 |
| `animate_orbits.py` | 动态轨道演示 | HTML（动画） | 时间演化、星座动态 |

## 最佳实践

### 1. **分层可视化策略**

```powershell
# 第一层：全景（50 颗卫星，快速播放）
python animate_orbits.py data/starlink.feather --max-sats 50 --speed 3.0 --output animations/overview.html

# 第二层：分组（10 颗同轨道面卫星）
python animate_orbits.py data/starlink.feather --satellite-ids <plane_1_sats> --output animations/plane_1.html

# 第三层：单星详细（含速度和基线）
python animate_orbits.py data/starlink.feather --satellite-ids STARLINK-1209 --show-velocity --show-sgp4 --output animations/single.html
```

### 2. **演示文稿集成**

生成多个视角的动画嵌入 PPT：
```powershell
# 俯视视角（展示覆盖范围）
--camera fixed --output animations/top_view.html

# 侧视视角（展示轨道倾角）
--camera follow --output animations/side_view.html

# 自由视角（交互探索）
--camera auto --output animations/interactive.html
```

### 3. **数据验证工作流**

```powershell
# 1. 快速检查数据质量
python animate_orbits.py data/new_data.feather --max-sats 3 --no-trail --speed 10.0 --output check.html

# 2. 对比 SGP4（如果有异常）
python animate_orbits.py data/new_data.feather --max-sats 1 --show-sgp4 --trail-length 50 --output sgp4_check.html
```

## 未来功能路线图

- [ ] 导出 MP4/GIF 格式（需 `kaleido`）
- [ ] 真实轨道 vs 预测对比动画
- [ ] 误差热图叠加
- [ ] 星下点轨迹投影到地球表面
- [ ] 可见性分析（地面站视角）
- [ ] 批量导出脚本（自动化生成所有卫星动画）

---

**文档版本**: 1.0  
**最后更新**: 2025-11-18  
**依赖**: Plotly 5.0+, Pandas, NumPy
