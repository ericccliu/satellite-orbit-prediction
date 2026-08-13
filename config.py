"""
配置文件模块
包含系统配置类和相关常量
"""

from dataclasses import dataclass, field
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class Scale:
    """统一管理数据归一化尺度"""
    # 原始数据的大致范围
    POS_LEO_MEAN: float = 7000.0  # LEO卫星轨道半径均值 (km)
    VEL_LEO_MEAN: float = 7.5     # LEO卫星速度均值 (km/s)

    # HPOP-SGP4 残差的初始尺度（会被 AUTO_RESIDUAL_SCALING 动态校准）
    POS_RESIDUAL_STD: float = 60.0  # 位置残差尺度 (km)
    VEL_RESIDUAL_STD: float = 0.06  # 速度残差尺度 (km/s)

    # 归一化开关
    NORMALIZE_STATE: bool = True
    
    # 最终用于归一化的值
    @property
    def POSITION_SCALE(self) -> float:
        return self.POS_RESIDUAL_STD if config.RESIDUAL_LEARNING else self.POS_LEO_MEAN

    @property
    def VELOCITY_SCALE(self) -> float:
        return self.VEL_RESIDUAL_STD if config.RESIDUAL_LEARNING else self.VEL_LEO_MEAN

@dataclass
class Config:
    """系统配置类"""
    # ======================= 模型架构选择 =======================
    # 'orbital_transformer' (推荐): 并行时空注意力 + DMS交叉注意力解码器 + 轨道位置编码
    # 'stgnn' (旧版): GAT/GATv2 + 1D时间卷积 + Transformer + 自回归解码
    MODEL_ARCHITECTURE: str = 'orbital_transformer'

    # 模型配置（通用）
    MODEL_CONV_TYPE: str = 'GAT' # 图卷积类型 ('GAT', 'GATv2', 'GCN', 'SAGE', 'GIN')
    USE_FLASH_ATTENTION: bool = True # 是否启用Flash Attention
    DECODER_OUTPUT_STEPS: int = 1 # 解码器单次预测步数（仅STGNN）
    USE_GRU_IN_BLOCK: bool = False # 是否在时空块中使用GRU（仅STGNN）
    USE_DIRECT_MULTISTEP: bool = True  # 直接多步（DMS）解码替代自回归
    DMS_CONTEXT_POOLING: str = 'last'  # 'last' or 'mean'
    HIDDEN_DIM: int = 128  # 隐藏维度（OrbitalTransformer默认128，STGNN建议64）
    # 可选：小模型模式（用于快速实验或边缘部署）
    USE_SMALL_MODEL: bool = False
    SMALL_MODEL_DIM: int = 64  # 当 USE_SMALL_MODEL=True 时替换 HIDDEN_DIM
    SEQ_LEN: int = 6
    PRED_LEN: int = 24
    NUM_LAYERS: int = 4

    # ======================= OrbitalTransformer 专属配置 =======================
    OT_ATTN_HEADS: int = 8          # 时间自注意力头数
    OT_DECODER_LAYERS: int = 2      # DMS解码器层数
    OT_FF_MULT: float = 2.0         # FFN隐藏维度倍数
    OT_USE_NODE_EMBEDDING: bool = False  # 节点顺序不稳定；默认保持置换等变性
    OT_ORBITAL_PERIOD_MIN: float = 92.0 # LEO轨道周期（分钟），用于轨道位置编码
    HEADS: int = 4
    DROPOUT: float = 0.15
    # 部署/硬件友好开关
    LOW_MEMORY_PRESET: bool = False          # 低显存（如 8GB）建议手动配合下列参数一起使用
    USE_TRANSFORMER: bool = True             # 可在低显存时关闭
    
    # 残差学习模式：HPOP 启用时自动为 True
    RESIDUAL_LEARNING: bool = True
    # Causal deployment contract.  ``tle_only`` models may consume only values
    # available at forecast time; their history is the SGP4 absolute state while
    # the supervised target may still be numerical-minus-SGP4 residuals.
    TASK_MODE: str = 'tle_only'  # 'tle_only' | 'tracking_assisted'
    MODEL_INPUT_MODE: str = 'sgp4_absolute'  # 'sgp4_absolute' | 'residual_history' | 'target_absolute'

    # 残差标签准入阈值：拒绝完全退化为 SGP4 的伪数值标签；合同通过后不再静默降级。
    BASELINE_SAFETY_CHECK: bool = True
    BASELINE_POS_TOL_KM: float = 1e-3        # 位置相似判定阈值（km），默认1米
    BASELINE_VEL_TOL_KM_S: float = 1e-6      # 速度相似判定阈值（km/s）
    
    # 数据归一化配置（重构）
    SCALE: Scale = field(default_factory=Scale)
    # 根据训练数据的残差分布自动更新 SCALE.POS/VEL_RESIDUAL_STD
    AUTO_RESIDUAL_SCALING: bool = True
    AUTO_RESIDUAL_QUANTILE: float = 0.90
    AUTO_RESIDUAL_MARGIN: float = 1.25
    AUTO_RESIDUAL_POS_RANGE: tuple = (20.0, 300.0)
    AUTO_RESIDUAL_VEL_RANGE: tuple = (0.02, 0.30)

    
    # 图构建配置
    GRAPH_STRATEGY: str = 'hybrid'
    GRAPH_CACHE: bool = True  # [PERFORMANCE] 启用图构建LRU缓存
    GRAPH_FAIL_FAST: bool = True  # 非法状态/构图异常应终止，合法空图仍允许
    MAX_DISTANCE: int = 4500  # km
    ADAPTIVE_PERCENTILE: int = 75
    # 位置与速度通道加权（提升 km 级位置RMSE 收敛）
    POSITION_LOSS_WEIGHT: float = 1.0  # 标准位置权重
    VELOCITY_LOSS_WEIGHT: float = 0.5  # 速度权重
    # 真实尺度位置损失锚点（km），用于直接优化最终评估指标
    REAL_POS_LOSS_WEIGHT: float = 0.01
    KNN_K: int = 3                     # k-NN 图邻居数量
    
    # [PERFORMANCE] 边特征配置
    EDGE_FEATURE_SET: str = 'rv_rtn'  # 'r': 仅位置, 'rv': 位置+速度, 'rv_rtn': +RTN投影, 'rv_rtn_dyn': +动态特征
    INCLUDE_RANGE_RATE: bool = True   # 添加距离变化率特征
    
    # [OPTIMIZATION] 增量图更新配置
    INCREMENTAL_GRAPH_UPDATE: bool = True   # 启用增量图更新（减少重复计算）
    POSITION_CHANGE_THRESHOLD_KM: float = 50.0  # 位置变化阈值，超过才重建边
    INCREMENTAL_UPDATE_RATIO: float = 0.15     # 变化节点比例阈值，超过则完全重建
    
    # [OPTIMIZATION] 轨道相位感知图构建
    USE_ORBITAL_PHASE_EDGES: bool = False       # 启用轨道相位感知边（实验性）
    PHASE_THRESHOLD_DEG: float = 30.0          # 相位差阈值（度）
    ALTITUDE_THRESHOLD_KM: float = 100.0       # 高度差阈值（km）
    
    # [OPTIMIZATION] 混合卷积架构
    USE_MIXED_CONV_LAYERS: bool = False        # 启用混合卷积类型
    CONV_TYPE_PER_LAYER: tuple = ('GAT', 'SAGE', 'GAT', 'GIN')  # 每层卷积类型
    
    # [OPTIMIZATION] 层次化解码器
    USE_HIERARCHICAL_DECODER: bool = False     # 启用层次化解码器（实验性）
    DECODER_COARSE_FACTOR: int = 4             # 粗粒度下采样因子
    
    @property
    def EDGE_ATTR_DIM(self) -> int:
        """根据 EDGE_FEATURE_SET 自动计算边特征维度"""
        dim_map = {'r': 7, 'rv': 14, 'rv_rtn': 20, 'rv_rtn_dyn': 21}  # +1 for range rate
        base_dim = dim_map.get(self.EDGE_FEATURE_SET, 7)
        # 如果启用距离变化率且不是已包含动态特征的模式
        if self.INCLUDE_RANGE_RATE and self.EDGE_FEATURE_SET != 'rv_rtn_dyn':
            return base_dim + 1
        return base_dim

    @property
    def NODE_FEATURE_DIM(self) -> int:
        """输入节点特征维度（位置/速度 + 可选空间天气特征）"""
        base = 6
        if getattr(self, 'INCLUDE_SPACE_WEATHER_FEATURES', False):
            base += len(getattr(self, 'SPACE_WEATHER_FEATURES', ('f107', 'Ap')))
        return base

    
    # 训练配置
    RANDOM_SEED: int = 42
    DETERMINISTIC_TRAINING: bool = True
    CUDNN_BENCHMARK: bool = False
    DETERMINISTIC_WARN_ONLY: bool = True
    MATMUL_PRECISION: str = 'high'
    # Teacher Forcing 设置：提高初期稳定性，逐步退火
    INITIAL_TEACHER_FORCING_RATIO: float = 1.0  # 初始概率（提高到1.0，前期更稳）
    TEACHER_FORCING_DECAY_RATE: float = 0.97    # 每 epoch 的衰减率（略快退火）
    TEACHER_FORCING_MIN: float = 0.10           # 最小Teacher Forcing概率下限（微降，后期更贴近自回归）
    PHYSICS_LOSS_WARMUP_EPOCHS: int = 20 # 物理约束预热期（推迟到20 epoch，确保模型先收敛）
    BATCH_SIZE: int = 2  # 增加批次大小以提高训练效率
    BATCH_SIZE_RANGE: tuple = (1, 16)
    LEARNING_RATE: float = 1.5e-4
    LEARNING_RATE_RANGE: tuple = (1e-6, 1e-3)
    WEIGHT_DECAY: float = 5e-5
    MAX_EPOCHS: int = 400  # 继续开放更长训练预算（结合早停避免浪费）
    PATIENCE: int = 20  # 减少耐心值 (30 -> 20)
    # 学习率调度器（可配置）
    LR_SCHEDULER_PATIENCE: int = 8
    LR_SCHEDULER_FACTOR: float = 0.6
    LR_SCHEDULER_MIN_LR: float = 5e-7
    WARMUP_EPOCHS: int = 3  # 减少warmup epochs
    # 课程学习（Curriculum）：先学短预测，再过渡到完整预测
    CURRICULUM_SHORT_PRED_LEN: int = 6   # ✅ 延长第一阶段（3→6步，避免过短导致过拟合）
    CURRICULUM_EPOCHS: int = 10          # ✅ 延长第一阶段（5→10 epochs，基础更扎实）
    CURRICULUM_MEDIUM_PRED_LEN: int = 12 # ✅ 调整第二阶段（6→12步）
    CURRICULUM_STAGE2_EPOCHS: int = 10   # ✅ 延长第二阶段（5→10 epochs）
    VALIDATE_FULL_HORIZON: bool = True  # 验证阶段固定使用完整预测步长

    # 损失函数与时间权重（缓解早期大误差）
    USE_HUBER_LOSS: bool = True
    HUBER_DELTA: float = 1.0
    LOSS_TEMPORAL_WEIGHTING: str = 'none'
    TEMPORAL_WEIGHT_MAX: float = 1.2
    TEMPORAL_WEIGHT_MODE: str = 'none'
    TEMPORAL_EXP_BETA: float = 0.08
    # 短期RMSE监控（前k步）
    LOG_SHORT_RMSE: bool = True
    SHORT_RMSE_STEPS: tuple = (3, 6)
    GRADIENT_CLIP: float = 1.0
    USE_MIXED_PRECISION: bool = True  # 使用混合精度训练
    GRAD_ACC_STEPS: int = 1           # 梯度累积步数（低显存时可>1）
    # ANN / 图构建优化
    USE_FAISS_ANN: bool = False       # 启用 FAISS 近似最近邻加速 KNN 图构建
    FAISS_THRESHOLD: int = 1000       # 节点数超过该阈值尝试使用 ANN
    FAISS_K: int = 10                 # ANN 搜索的近邻数量（将自动去除自身）
    # 编译优化（在 Windows 上默认禁用，由 model_architecture 检测）
    USE_TORCH_COMPILE: bool = True
    
    # 物理常数
    GM: float = 3.986004418e5  # Earth's gravitational parameter km³/s²
    
    # 数据配置
    TOTAL_HOURS: int = 64  # 使用更长的时间序列数据进行训练
    TIME_STEP_HOURS: float = 0.1  # 每步时间间隔（小时）
    # None 表示运行时当前 UTC；可设 ISO-8601 UTC 时间以复现实验时间轴。
    PROPAGATION_START_UTC: str | None = None
    # Windows spawn 会为每个 SGP4 worker 重载 Torch/SciPy，短任务默认串行更快且更稳。
    SGP4_PARALLEL_WORKERS: int = 1
    # 数据清洗与分层抽样
    ENABLE_DATA_CLEANING: bool = True
    CLEAN_VELOCITY_RANGE_KM_S: tuple = (6.5, 8.5)   # 速度模长合理范围（LEO经验值）
    CLEAN_ECC_MAX: float = 0.2                      # 偏心率上限（宽松）
    CLEAN_MAX_OUTLIER_Z: float = 5.0                # 极端异常值剔除阈
    STRATIFIED_SPLIT: bool = True                   # 启用按高度/倾角/轨道面分层划分
    STRATA_VAL_RATIO: float = 0.2                   # 验证集比例
    STRATA_ALT_BINS: int = 4                        # 高度分箱数量（按四分位）
    STRATA_INC_BINS: tuple = (0, 30, 60, 90)        # 倾角分箱边界（度）
    # 训练节点数量上限（控制整图规模）
    MAX_NODES_TRAIN: int | None = None              # 训练集总节点上限（None 为不限制）
    MAX_NODES_PER_STRATUM: int | None = None        # 每个层（plane_id,alt_bin,inc_bin）最多节点数
    # 划分模式：'stratified'（默认按层均衡）| 'shell_holdout'（整壳层/分箱留出做验证）
    SPLIT_MODE: str = 'stratified'
    # Optional categorical column used as the primary split stratum.  The
    # multi-constellation benchmark uses ``constellation_id`` so every group
    # contributes complete, satellite-disjoint validation units.
    SPLIT_GROUP_COLUMN: str | None = None
    SATELLITE_LEVEL_ISOLATION: bool = True
    HOLDOUT_ALT_BINS: tuple = tuple()               # 留出验证的 alt_bin 值集合（可空）
    HOLDOUT_INC_BINS: tuple = tuple()               # 留出验证的 inc_bin 值集合（可空）
    
    # API配置
    MAX_SATELLITES: int = 50
    DEFAULT_PREDICTION_HORIZON: int = 24 # 与默认检查点 PRED_LEN 保持一致
    MAX_PREDICTION_HORIZON: int = 48 # 新增：最大预测步数
    PREDICTION_BATCH_SIZE: int = 8 # 新增：预测批次大小
    PREDICTION_INTERVAL_SECONDS: int = 1
    TLE_CACHE_DURATION_HOURS: int = 24 # TLE数据缓存时长（小时）
    # 推理输出控制（prediction_service / predict_constellation）
    INFERENCE_OUTPUT_MODE: str = 'absolute'   # 'absolute' | 'residual'
    PREDICTION_DECOUPLE_BASELINE: bool = False  # True=跳过基线叠加

    
    # 数据配置
    AUGMENT_DATA: bool = False
    INCLUDE_SPACE_WEATHER_FEATURES: bool = False
    SPACE_WEATHER_FEATURES: tuple = ('f107', 'Ap')
    # 空间天气索引缓存配置
    ENABLE_SPACE_WEATHER_CACHE: bool = True  # 是否启用空间天气数据持久化
    SPACE_WEATHER_CACHE_FILE: str = 'data/space_weather_indices.csv'  # 缓存文件路径 (CSV)
    SPACE_WEATHER_CACHE_APPEND: bool = True  # 是否采用追加+去重方式保存
    SPACE_WEATHER_NEAREST_MINUTES_TOL: int = 120  # 最近邻匹配容差（分钟）
    SPACE_WEATHER_PREFETCH_PAD_HOURS: int = 12    # 预取时向前/向后扩展小时数
    SPACE_WEATHER_PREFETCH_STEP_HOURS: float = 3.0  # 预取采样步长（小时）
    SPACE_WEATHER_FORCE_REFRESH: bool = False     # 强制忽略已有缓存重新下载
    
    # ======================= 数值传播/合成监督配置 =======================
    # simplified 后端只是 J2+简化阻力传播器，不是独立轨道真值。
    # 它适合传播器代理实验；真实轨道修正仍需要精密星历/轨道确定数据。
    USE_HPOP_LABELS: bool = True              # 显式启用数值传播生成的合成标签
    HPOP_BACKEND: str = 'auto'                # 'auto', 'poliastro', 'simplified', 'gmat'
    HPOP_INCLUDE_J2: bool = True              # J2 地球扁率摄动
    HPOP_INCLUDE_DRAG: bool = True            # 大气阻力
    HPOP_INCLUDE_SRP: bool = False            # 太阳辐射压力
    HPOP_INCLUDE_THIRD_BODY: bool = False     # 第三体引力 (日/月)
    HPOP_ATMOSPHERE_MODEL: str = 'exponential'  # 'exponential', 'nrlmsise00'
    HPOP_SPACECRAFT_MASS_KG: float = 260.0    # 航天器质量 (Starlink ~260kg)
    HPOP_CROSS_SECTION_M2: float = 10.0       # 有效横截面积
    HPOP_CD: float = 2.2                      # 阻力系数
    HPOP_INTEGRATOR: str = 'DOP853'           # 数值积分器
    HPOP_RTOL: float = 1e-10                  # 相对容差
    HPOP_ATOL: float = 1e-12                  # 绝对容差
    HPOP_CACHE_DIR: str = 'data/hpop_cache'   # HPOP结果缓存目录
    HPOP_PARALLEL_WORKERS: int = 20            # 并行传播worker数
    HPOP_USE_PROCESS_POOL: bool = True       # True=进程池并行HPOP（实验，重建timescale避免pickle问题）

    # GMAT R2026a 可选数值传播后端。auto 不会隐式选择 GMAT，避免不同机器生成
    # 不同标签。TLE 是 SGP4 平均根数，默认禁止把 TLE→GMAT 切换结果当精密真值；
    # 显式实验开关只适用于传播器敏感性/代理模型研究。
    GMAT_ROOT: str = 'gmat-win-R2026a'
    GMAT_EXECUTABLE: str | None = None
    GMAT_TIMEOUT_SECONDS: float = 120.0
    GMAT_MAX_WORKERS: int = 1
    GMAT_ALLOW_TLE_SEEDED_EXPERIMENT: bool = False
    ALLOW_EXPERIMENTAL_NUMERICAL_LABELS: bool = False
    GMAT_REQUIRE_EOP_COVERAGE: bool = True
    GMAT_ALLOW_PREDICTED_SPACE_WEATHER: bool = False
    GMAT_KEEP_TEMPORARY_FILES: bool = False
    GMAT_GRAVITY_DEGREE: int = 70
    GMAT_GRAVITY_ORDER: int = 70
    GMAT_GRAVITY_FILE: str = 'EGM96.cof'
    GMAT_ATMOSPHERE_MODEL: str = 'NRLMSISE00'
    GMAT_SPACE_WEATHER_MODE: str = 'constant'  # 'constant' or 'files'
    GMAT_CSSI_SPACE_WEATHER_FILE: str | None = None
    GMAT_SCHATTEN_FILE: str | None = None
    GMAT_F107: float = 150.0
    GMAT_F107A: float = 150.0
    GMAT_MAGNETIC_INDEX: float = 3.0
    GMAT_INTEGRATOR: str = 'RungeKutta89'
    GMAT_INITIAL_STEP_SECONDS: float = 10.0
    GMAT_MINIMUM_STEP_SECONDS: float = 0.001
    GMAT_MAXIMUM_STEP_SECONDS: float = 60.0
    GMAT_ACCURACY: float = 1e-11
    GMAT_MAX_STEP_ATTEMPTS: int = 50
    GMAT_RELATIVISTIC_CORRECTION: bool = True
    GMAT_SGP4_POSITION_TOLERANCE_KM: float = 0.1
    GMAT_SGP4_VELOCITY_TOLERANCE_KM_S: float = 1e-4

    # Canonical state contract used by Skyfield and the GMAT EarthICRF adapter.
    COORDINATE_FRAME: str = 'GCRS'
    TIME_SCALE: str = 'UTC'
    # 🔧 修复：添加残差模式教师模型路径，并调整优先级
    SOTA_TEACHER_MODEL_PATHS: tuple = (
        'models/best_model_residual.pth',      # ✅ 残差模式优先（通常精度更高）
        'models/best_model_absolute.pth',      # ✅ 绝对模式备用
        'models/best_model_residual_simplified.pth',  # 简化版残差
        'models/best_model_absolute_simplified.pth',  # 简化版绝对
    )
    DISTILLED_OUTPUT_PATH: str = 'data/distilled_sota.parquet'
    DISTILLED_OUTPUT_FORMAT: str = 'parquet'
    STUDENT_MODEL_PATH: str = 'models/student_model.pth'
    STUDENT_DISTILL_FILE: str = 'data/distilled_sota.parquet'
    STUDENT_HIDDEN_DIM: int = 512
    STUDENT_LR: float = 1e-3
    STUDENT_EPOCHS: int = 600
    STUDENT_WEIGHT_DECAY: float = 2e-5
    STUDENT_CLUSTER_PARTS: int = 16
    STUDENT_CLUSTER_BATCH_SIZE: int = 16
    STUDENT_GRAD_ACC_STEPS: int = 2
    STUDENT_POS_LOSS_WEIGHT: float = 1.5
    STUDENT_VEL_LOSS_WEIGHT: float = 0.5

    # ======================= 多壳层星座优化配置 =======================
    ENABLE_SHELL_IDENTIFICATION: bool = True  # 启用壳层识别（semi-major-axis/inclination/eccentricity 聚类）
    SHELL_CLUSTERING_METHOD: str = 'kmeans'   # 'kmeans' | 'dbscan'
    SHELL_KMEANS_N: int | None = None        # None 时自动估计（回退为 6）
    SHELL_DBSCAN_EPS: float = 0.05           # 归一化特征空间半径（仅 dbscan）
    SHELL_DBSCAN_MIN_SAMPLES: int = 10       # DBSCAN最小簇样本数
    SHELL_BALANCE_SAMPLING: bool = True      # 壳层内样本均衡（下采样到最小样本数）
    SHELL_MIN_SAMPLES_PER_SHELL: int = 20    # 壳层少于该值不做下采样（保留全部）
    ADAPTIVE_PHYSICS_CONSTRAINTS: bool = False  # 暂时禁用自适应物理约束以排查不稳定性
    SHELL_ALTITUDE_LOW_KM: float = 600.0       # 低轨道高度阈值（km）
    SHELL_ALTITUDE_HIGH_KM: float = 700.0      # 高轨道高度阈值（km）
    SHELL_PHYSICS_WEIGHTS: dict = field(default_factory=lambda: {
        'low_altitude': {
            'PHYSICS_SCALE': 1.6,  # 强化能量守恒/半长轴衰减
            'MANEUVER_SCALE': 1.4,
        },
        'mid_altitude': {
            'PHYSICS_SCALE': 1.0,
            'MANEUVER_SCALE': 1.0,
        },
        'high_altitude': {
            'PHYSICS_SCALE': 0.8,  # 高轨道主摄动不同，适度减弱统一能量约束
            'MANEUVER_SCALE': 0.6,
        }
    })

    # 局部序列（预测窗口）策略：是否允许部分预测长度样本进入批次
    ALLOW_PARTIAL_HORIZON: bool = True  # True=填充+mask；False=直接丢弃不足 PRED_LEN 的样本
    MIN_EFFECTIVE_PRED_RATIO: float = 0.5  # 允许的最小有效预测比例（pred_len_short / PRED_LEN）

    # 物理约束精细化：是否按节点高度分别缩放物理损失（替代批次均值）
    PER_NODE_PHYSICS_SCALING: bool = True

    # 损失函数权重
    PHYSICS_LOSS_WEIGHT: float = 0.001
    MANEUVER_LOSS_WEIGHT: float = 0.0
    PLANE_STABILITY_LOSS_WEIGHT: float = 0.002 # (0.02 -> 0.002)
    SEMI_MAJOR_AXIS_DECAY_LOSS_WEIGHT: float = 0.0002 # (0.002 -> 0.0002)

# 全局配置实例
config = Config()

# 1) 基本定义
# - 单步时间间隔（小时）：Δt_step = config.TIME_STEP_HOURS
# - 实际轨道时间范围（小时）：T_actual_hours = config.TOTAL_HOURS
# - 实际轨道采样点数（近似）：N_actual ≈ T_actual_hours / Δt_step

# 2) 一次性前向预测（one-shot）
# - 若模型输出步数为 model_steps（通常等于 config.PRED_LEN），
#   则预测总时长（小时）：T_pred_hours ≈ model_steps × Δt_step
# - 注意：命令行的 --prediction-horizon 可能受模型实现限制；若模型输出步数固定，
#   则以模型输出为准（可通过“多步滚动”扩展预测时长，见第3点）。

# 3) 多步滚动预测（rollout）
# - 当使用 visualize_orbit.py 的 --extend-prediction 时：
#   - 若给定 --rollout-steps，滚动步数 rollout_steps = 指定值
#   - 若给定 --rollout-hours，滚动步数 rollout_steps = round(rollout_hours / Δt_step)
#   - 预测总时长（小时）：T_rollout_hours = rollout_steps × Δt_step
# - 在残差学习模式下，滚动过程中会把“反归一化后的残差”叠加到 SGP4 基线，得到绝对 ECI 位置。

# 4) 单位换算
# - 分钟：T_minutes = T_hours × 60
# - 秒：T_seconds = T_hours × 3600

# 5) 示例（以本仓库当前默认配置为例）
# - 当前 Δt_step = TIME_STEP_HOURS = 0.1 小时（≈ 6 分钟/步）
# - 若模型一次性输出 12 步：T_pred_hours ≈ 12 × 0.1 = 1.2 小时（72 分钟）
# - 若想滚动到 12 小时：rollout_steps = 12 / 0.1 = 120 步，T_rollout_hours = 12 小时

# 6) 可视化对齐策略（仅说明用）
# - 默认“短窗口对齐”：真实轨道从 SEQ_LEN 开始取与预测等长的片段（时间同步、公平对比）
# - “全时长显示”：真实轨道使用全部时长，预测仅做显示插值到相同点数（不改变预测的物理时间跨度）
