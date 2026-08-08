"""
Interactive entry point for training / evaluation / two-stage distillation.
Designed for Windows PowerShell but works on any platform.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import config, logger


def _run_subprocess(cmd: List[str], description: str) -> None:
    """Run a subprocess and raise on non-zero exit codes."""
    print("执行:", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed with exit code {result.returncode}")


def _parse_groups(text: str, default: Optional[List[str]] = None) -> List[str]:
    default_groups = default or ["starlink", "oneweb"]
    parsed = [item.strip() for item in text.split() if item.strip()]
    return parsed if parsed else default_groups


def _apply_quick_profile() -> None:
    """Apply a conservative quick-run profile for faster iteration."""
    config.USE_SMALL_MODEL = True
    config.HIDDEN_DIM = min(getattr(config, "HIDDEN_DIM", 128), getattr(config, "SMALL_MODEL_DIM", 64))
    config.BATCH_SIZE = min(getattr(config, "BATCH_SIZE", 4), 4)
    config.GRAD_ACC_STEPS = max(1, getattr(config, "GRAD_ACC_STEPS", 1))
    config.MAX_NODES_TRAIN = int(getattr(config, "MAX_NODES_TRAIN", 400) or 400)
    config.MAX_NODES_VAL = int(getattr(config, "MAX_NODES_VAL", 200) or 200)
    config.MAX_EPOCHS = min(getattr(config, "MAX_EPOCHS", 50), 50)
    logger.info(
        "Quick profile applied: hidden_dim=%s batch=%s max_epochs=%s max_nodes_train=%s",
        config.HIDDEN_DIM,
        config.BATCH_SIZE,
        config.MAX_EPOCHS,
        config.MAX_NODES_TRAIN,
    )


def _collect_data_options(default_groups: Optional[List[str]] = None) -> Dict:
    groups_default = default_groups or ["starlink", "oneweb"]
    groups_text = input(
        f"Celestrak 分组（空格分隔，留空={' '.join(groups_default)}）: "
    ).strip()
    tle_file = input("本地TLE文件路径（留空=在线获取）: ").strip() or None
    max_sats = _prompt_int("每组最大卫星数（留空=不限）", None)
    return {
        "groups": _parse_groups(groups_text, groups_default),
        "tle_file": tle_file,
        "max_sats": max_sats,
    }


def _prompt_bool(prompt: str, default: bool = False) -> bool:
    suffix = "Y/n" if default else "y/N"
    choice = input(f"{prompt} ({suffix}): ").strip().lower()
    if not choice:
        return default
    return choice in {"y", "yes"}


def _prompt_int(prompt: str, default: Optional[int]) -> Optional[int]:
    text = input(f"{prompt} [{default if default is not None else ''}]: ").strip()
    if not text:
        return default
    return int(text)


def _prompt_float(prompt: str, default: float) -> float:
    text = input(f"{prompt} [{default}]: ").strip()
    if not text:
        return default
    return float(text)


def print_banner() -> None:
    arch = getattr(config, 'MODEL_ARCHITECTURE', 'orbital_transformer')
    arch_label = 'OrbitalTransformer' if arch == 'orbital_transformer' else 'STGNN'
    banner = (
        "\n"
        "╔══════════════════════════════════════════════════════════════╗\n"
        f"║      Satellite Orbit Trainer ({arch_label})      ║\n"
        "╚══════════════════════════════════════════════════════════════╝\n"
    )
    print(banner)


def interactive_config() -> None:
    """Allow users to tweak key config values before training."""
    print("\n🔧 当前训练配置")
    print("-" * 50)
    arch = getattr(config, 'MODEL_ARCHITECTURE', 'orbital_transformer')
    print(f"· 模型架构            : {arch}")
    print(f"· 隐藏维度            : {config.HIDDEN_DIM}")
    print(f"· 序列长度            : {config.SEQ_LEN}")
    print(f"· 预测长度            : {config.PRED_LEN}")
    print(f"· 批次大小            : {config.BATCH_SIZE}")
    print(f"· 学习率              : {config.LEARNING_RATE}")
    print(f"· 最大 Epoch          : {config.MAX_EPOCHS}")
    print(f"· 早停耐心            : {config.PATIENCE}")
    print(f"· 低内存预设          : {config.LOW_MEMORY_PRESET}")
    
    # HPOP 配置
    print("\n🛰️  HPOP 高精度传播配置")
    use_hpop = getattr(config, 'USE_HPOP_LABELS', True)
    print(f"· 使用 HPOP 标签      : {use_hpop}")
    if use_hpop:
        print(f"· HPOP 后端           : {getattr(config, 'HPOP_BACKEND', 'auto')}")
        print(f"· 包含 J2 摄动        : {getattr(config, 'HPOP_INCLUDE_J2', True)}")
        print(f"· 包含大气阻力        : {getattr(config, 'HPOP_INCLUDE_DRAG', True)}")
        print(f"· 训练模式            : 残差学习 (HPOP - SGP4)")
    else:
        print(f"· 训练模式            : 绝对模式 (SGP4 only)")

    if not _prompt_bool("需要修改配置吗?", default=False):
        # 快速 HPOP 开关
        if _prompt_bool("禁用 HPOP 高精度传播（使用 SGP4 绝对模式）?", default=False):
            config.USE_HPOP_LABELS = False
            config.RESIDUAL_LEARNING = False
        return

    print("\n⚙️  快捷预设")
    print("1. 标准配置")
    print("2. 低内存 (≈8GB GPU)")
    print("3. 自定义")
    preset = input("选择预设 [1]: ").strip() or "1"

    if preset == "2":
        config.LOW_MEMORY_PRESET = True
        config.HIDDEN_DIM = 96
        config.NUM_LAYERS = 3
        config.USE_TRANSFORMER = False
        config.GRAD_ACC_STEPS = 4
        config.BATCH_SIZE = 2
        config.MAX_NODES_TRAIN = 800
        print("✅ 已应用低内存预设")
    elif preset == "3":
        # 模型架构选择
        print("\n🚀 模型架构")
        print("1. OrbitalTransformer (推荐: 并行时空注意力 + DMS解码器)")
        print("2. STGNN (旧版: GAT + 1D时间卷积 + 自回归解码)")
        arch_choice = input("选择架构 [1]: ").strip() or "1"
        if arch_choice == "2":
            config.MODEL_ARCHITECTURE = 'stgnn'
        else:
            config.MODEL_ARCHITECTURE = 'orbital_transformer'
        
        config.HIDDEN_DIM = _prompt_int("隐藏维度", config.HIDDEN_DIM)
        config.SEQ_LEN = _prompt_int("序列长度", config.SEQ_LEN)
        config.PRED_LEN = _prompt_int("预测长度", config.PRED_LEN)
        config.BATCH_SIZE = _prompt_int("批次大小", config.BATCH_SIZE)
        config.LEARNING_RATE = _prompt_float("学习率", config.LEARNING_RATE)
        config.MAX_EPOCHS = _prompt_int("最大 Epoch", config.MAX_EPOCHS)
        config.PATIENCE = _prompt_int("早停耐心", config.PATIENCE)
        # 规模控制（内存友好）
        mn = _prompt_int("训练集最大节点数 (MAX_NODES_TRAIN，留空不限)", getattr(config, "MAX_NODES_TRAIN", None))
        if mn is not None:
            config.MAX_NODES_TRAIN = mn
        mp = _prompt_int("每层最大节点数 (MAX_NODES_PER_STRATUM，留空不限)", getattr(config, "MAX_NODES_PER_STRATUM", None))
        if mp is not None:
            config.MAX_NODES_PER_STRATUM = mp
        mv = _prompt_int("验证集最大节点数 (MAX_NODES_VAL，留空不限)", getattr(config, "MAX_NODES_VAL", None))
        if mv is not None:
            config.MAX_NODES_VAL = mv

        print("\n📐 模型架构")
        conv = input(f"图卷积类型 (GAT/GATv2/GCN/SAGE) [{config.MODEL_CONV_TYPE}]: ").strip()
        if conv:
            config.MODEL_CONV_TYPE = conv
        if config.MODEL_ARCHITECTURE == 'stgnn':
            config.USE_GRU_IN_BLOCK = _prompt_bool("在时空块中加入 GRU?", config.USE_GRU_IN_BLOCK)
            config.DECODER_OUTPUT_STEPS = _prompt_int("解码器多步输出", config.DECODER_OUTPUT_STEPS)
        else:
            # OrbitalTransformer 特有参数
            config.OT_ATTN_HEADS = _prompt_int("时间注意力头数 (OT_ATTN_HEADS)", getattr(config, 'OT_ATTN_HEADS', 8))
            config.OT_DECODER_LAYERS = _prompt_int("解码器层数 (OT_DECODER_LAYERS)", getattr(config, 'OT_DECODER_LAYERS', 2))
        config.INCLUDE_SPACE_WEATHER_FEATURES = _prompt_bool(
            "拼接空间天气特征 (F10.7/Ap)?",
            getattr(config, "INCLUDE_SPACE_WEATHER_FEATURES", False),
        )
        # 图策略与稀疏度
        gs = input(f"图策略 (orbital_plane/distance/knn/hybrid/multiscale) [{getattr(config,'GRAPH_STRATEGY','hybrid')}]: ").strip()
        if gs:
            config.GRAPH_STRATEGY = gs
        if getattr(config, 'GRAPH_STRATEGY', 'hybrid') == 'knn':
            k = _prompt_int("KNN 邻居数 K", getattr(config, 'KNN_K', 5))
            if k is not None:
                config.KNN_K = k
        
        # HPOP 高精度传播配置
        print("\n🛰️  HPOP 高精度传播")
        config.USE_HPOP_LABELS = _prompt_bool(
            "使用 HPOP 高精度标签（推荐）?",
            getattr(config, "USE_HPOP_LABELS", True),
        )
        if config.USE_HPOP_LABELS:
            hpop_backend = input(f"HPOP 后端 (auto/poliastro/simplified/gmat) [{getattr(config, 'HPOP_BACKEND', 'auto')}]: ").strip()
            if hpop_backend:
                config.HPOP_BACKEND = hpop_backend
            if str(getattr(config, 'HPOP_BACKEND', 'auto')).lower() == 'gmat':
                print(
                    "GMAT seeded from a TLE is a propagation-sensitivity experiment, "
                    "not precision orbit truth."
                )
                config.GMAT_ALLOW_TLE_SEEDED_EXPERIMENT = _prompt_bool(
                    "Explicitly allow the TLE-seeded GMAT experiment?",
                    getattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", False),
                )
                config.ALLOW_EXPERIMENTAL_NUMERICAL_LABELS = _prompt_bool(
                    "Allow fully-provenanced experimental labels into training?",
                    getattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", False),
                )
            config.HPOP_INCLUDE_J2 = _prompt_bool("包含 J2 地球扁率摄动?", getattr(config, "HPOP_INCLUDE_J2", True))
            config.HPOP_INCLUDE_DRAG = _prompt_bool("包含大气阻力?", getattr(config, "HPOP_INCLUDE_DRAG", True))
        # HPOP 时自动启用残差学习
        config.RESIDUAL_LEARNING = config.USE_HPOP_LABELS
    else:
        print("✅ 使用标准配置")

    print("\n📋 配置摘要")
    print(f"· 设备                 : {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"· 模型架构             : {getattr(config, 'MODEL_ARCHITECTURE', 'orbital_transformer')}")
    print(f"· 隐藏维度             : {config.HIDDEN_DIM}")
    print(f"· 序列/预测长度        : {config.SEQ_LEN} / {config.PRED_LEN}")
    print(f"· 学习率 / 批次        : {config.LEARNING_RATE} / {config.BATCH_SIZE}")
    use_hpop = getattr(config, 'USE_HPOP_LABELS', True)
    if use_hpop:
        print(f"· 训练模式             : 残差学习 (HPOP - SGP4)")
        print(f"· HPOP 后端            : {getattr(config, 'HPOP_BACKEND', 'auto')}")
    else:
        print(f"· 训练模式             : 绝对模式 (SGP4 only)")


def check_environment() -> bool:
    """Verify PyTorch + key dependencies exist."""
    print("\n🔍 环境检查")
    print("-" * 50) 
    ok = True

    try:
        print(f"· PyTorch 版本         : {torch.__version__}")
        print(f"· CUDA 可用            : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"· CUDA 版本            : {torch.version.cuda}")
            print(f"· GPU 数量             : {torch.cuda.device_count()}")
    except Exception as exc:
        print(f"⚠️  PyTorch 检测失败: {exc}")
        ok = False

    required_modules = ("numpy", "pandas", "torch_geometric")
    optional_modules = ("sklearn", "skyfield", "aiohttp", "faiss")

    print("\n📦 依赖检查（必需）")
    for module in required_modules:
        try:
            __import__(module)
            print(f"· {module} ✅")
        except ImportError:
            print(f"· {module} ❌ (必需)")
            ok = False

    print("\n📦 依赖检查（可选）")
    for module in optional_modules:
        try:
            __import__(module)
            print(f"· {module} ✅")
        except ImportError:
            print(f"· {module} ⚠️  (可选)")

    # HPOP 后端检查（可选）
    print("\n🛰️  HPOP 后端可用性")
    try:
        from hpop_propagator import check_hpop_backends
        backends = check_hpop_backends()
        for name, available in backends.items():
            status = "✅" if available else "❌ (可选)"
            print(f"· {name}: {status}")
        if not any(backends.values()):
            print("⚠️  无可用 HPOP 后端，将回退到 SGP4+噪声模式")
    except ImportError:
        print("· hpop_propagator 模块未找到 ❌")

    required_files = [
        "config.py",
        "data_acquisition.py",
        "data_preprocessing.py",
        "graph_construction.py",
        "model_architecture.py",
        "training.py",
        "dataset.py",
    ]
    print("\n📁 关键文件")
    for file in required_files:
        status = "✅" if os.path.exists(file) else "❌"
        print(f"{status} {file}")
        if not os.path.exists(file):
            ok = False
    return ok


def create_training_directories() -> None:
    for directory in ("models", "checkpoints", "logs", "data", "results"):
        os.makedirs(directory, exist_ok=True)


def find_latest_checkpoint(checkpoint_dir: str = "models") -> Optional[str]:
    checkpoint_dirs = [checkpoint_dir, "checkpoints"] if checkpoint_dir != "checkpoints" else [checkpoint_dir]

    if config.RESIDUAL_LEARNING:
        preferred, fallback = "best_model_residual.pth", "best_model_absolute.pth"
    else:
        preferred, fallback = "best_model_absolute.pth", "best_model_residual.pth"

    for directory in checkpoint_dirs:
        if not os.path.exists(directory):
            continue
        for name in (preferred, fallback, "best_model.pth"):
            path = os.path.join(directory, name)
            if os.path.exists(path):
                logger.info("加载检查点: %s", path)
                return path

    candidates: List[str] = []
    for directory in checkpoint_dirs:
        if not os.path.exists(directory):
            continue
        candidates.extend(
            os.path.join(directory, f)
            for f in os.listdir(directory)
            if f.endswith(".pth") and "simplified" not in f
        )
    if not candidates:
        return None
    latest = max(candidates, key=os.path.getmtime)
    logger.warning("使用最新的检查点: %s", latest)
    return latest


def get_training_mode() -> Tuple[str, Optional[Dict]]:
    print("\n🎯 训练模式")
    print("1. 完整训练（数据获取 + HPOP传播 + 模型训练）")
    print("2. 快速训练（使用缓存数据）")
    print("3. 继续训练（加载检查点）")
    print("4. 仅数据准备（含HPOP传播）")
    print("5. 仅评估")
    print("6. 二阶段蒸馏流水线（教师→蒸馏→学生）")
    print("7. 快速测试（少量卫星验证流程）")
    choice = input("选择模式 [1]: ").strip() or "1"

    mapping = {
        "1": "full",
        "2": "quick",
        "3": "resume",
        "4": "data_only",
        "5": "eval_only",
        "6": "two_stage",
        "7": "quick_test",
    }
    mode = mapping.get(choice, "full")
    
    if mode == "quick_test":
        max_sats = _prompt_int("测试卫星数量", 10)
        max_epochs = _prompt_int("最大 Epoch", 1)
        return mode, {"max_sats": max_sats, "max_epochs": max_epochs}

    if mode in {"full", "quick", "resume", "data_only", "eval_only"}:
        default_groups = ["starlink"] if mode == "quick" else ["starlink", "oneweb"]
        options: Dict = _collect_data_options(default_groups=default_groups)
        if mode in {"full", "quick", "resume"}:
            max_epochs = _prompt_int("最大 Epoch（留空使用配置）", None)
            if max_epochs is not None:
                options["max_epochs"] = int(max_epochs)

        if mode == "resume":
            ckpt = input("输入检查点路径（留空自动查找）: ").strip()
            if ckpt:
                options["checkpoint"] = ckpt

        return mode, options

    if mode == "two_stage":
        groups = input("Celestrak 分组（空格分隔，留空=starlink oneweb）: ").strip()
        groups_list = _parse_groups(groups, ["starlink", "oneweb"])
        tle_file = input("本地TLE文件路径（留空=使用在线分组）: ").strip() or None
        max_sats = _prompt_int("每组最大卫星数（留空=不限）", None)
        distill_out = input(f"蒸馏数据输出 [{config.DISTILLED_OUTPUT_PATH}]: ").strip() or config.DISTILLED_OUTPUT_PATH
        teacher_ckpt = input("教师 checkpoint（可多个，空格分隔，留空使用配置）: ").strip()
        stage1_epochs = _prompt_int("阶段1最大 Epoch (留空使用配置)", None)
        stage2_epochs = _prompt_int("阶段2最大 Epoch (留空使用配置)", None)
        skip_stage1 = _prompt_bool("跳过阶段1?", False)
        skip_distill = _prompt_bool("跳过阶段2?", False)
        skip_stage2 = _prompt_bool("跳过阶段3?", False)
        return mode, {
            "groups": groups_list,
            "tle_file": tle_file,
            "max_sats": max_sats,
            "distill_out": distill_out,
            "teacher_ckpt": teacher_ckpt.split() if teacher_ckpt else [],
            "stage1_epochs": stage1_epochs,
            "stage2_epochs": stage2_epochs,
            "skip_stage1": skip_stage1,
            "skip_distill": skip_distill,
            "skip_stage2": skip_stage2,
        }

    return mode, {}


async def start_training(mode: str, options: Optional[Dict]):
    print(f"\n🚀 启动模式: {mode}")
    opts = options or {}

    if mode == "quick":
        _apply_quick_profile()
        logger.info("快速模式已启用")

    if opts.get("max_epochs") is not None:
        config.MAX_EPOCHS = int(opts["max_epochs"])
        logger.info("覆盖最大 Epoch: %s", config.MAX_EPOCHS)

    if mode == "data_only":
        from train_model import prepare_data

        df = await prepare_data(
            opts.get("groups"),
            opts.get("tle_file"),
            opts.get("max_sats"),
        )
        print(f"✅ 数据准备完成：{len(df)} 颗卫星")
        return

    if mode == "quick_test":
        max_sats = opts.get("max_sats", 10)
        max_epochs = opts.get("max_epochs", 1)
        cmd = [
            sys.executable, "train_model.py",
            "--groups", "starlink",
            "--max-sats", str(max_sats),
            "--max-epochs", str(max_epochs),
        ]
        print(f"🧪 快速测试: {max_sats} 颗卫星, {max_epochs} 个 Epoch")
        _run_subprocess(cmd, "quick_test")
        return

    if mode == "two_stage":
        cmd = [sys.executable, "run_two_stage.py", "--groups", *opts.get("groups", ["starlink", "oneweb"])]
        if opts.get("tle_file"):
            cmd += ["--tle-file", str(opts["tle_file"])]
        if opts.get("max_sats") is not None:
            cmd += ["--max-sats", str(opts["max_sats"])]
        cmd += ["--distill-out", opts.get("distill_out", config.DISTILLED_OUTPUT_PATH)]
        for ckpt in opts.get("teacher_ckpt", []):
            cmd += ["--teacher-checkpoint", ckpt]
        if opts.get("stage1_epochs") is not None:
            cmd += ["--stage1-epochs", str(opts["stage1_epochs"])]
        if opts.get("stage2_epochs") is not None:
            cmd += ["--stage2-epochs", str(opts["stage2_epochs"])]
        if opts.get("skip_stage1"):
            cmd.append("--skip-stage1")
        if opts.get("skip_distill"):
            cmd.append("--skip-distill")
        if opts.get("skip_stage2"):
            cmd.append("--skip-stage2")
        _run_subprocess(cmd, "two_stage")
        return

    from train_model import (
        _resolve_residual_mode,
        create_datasets,
        create_model,
        prepare_data,
        setup_training_environment,
    )
    from training import SatelliteTrainer
    from graph_construction import SatelliteGraphBuilder

    setup_training_environment()

    satellites_df = await prepare_data(
        opts.get("groups"),
        opts.get("tle_file"),
        opts.get("max_sats"),
    )
    if satellites_df is None or getattr(satellites_df, "empty", False):
        raise RuntimeError("prepare_data 没有返回有效数据。")

    config.RESIDUAL_LEARNING = _resolve_residual_mode(satellites_df)

    graph_builder = SatelliteGraphBuilder(
        strategy=getattr(config, "GRAPH_STRATEGY", "hybrid"),
        max_distance=config.MAX_DISTANCE,
    )
    train_loader, val_loader = create_datasets(satellites_df, graph_builder)

    model = create_model(len(satellites_df))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = SatelliteTrainer(
        model=model,
        train_loader=None if mode == "eval_only" else train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=1 if mode == "eval_only" else config.MAX_EPOCHS,
        patience=config.PATIENCE,
    )

    if mode == "eval_only":
        val_rmse_real, val_rmse_norm = trainer.evaluate()
        logger.info("✅ 评估完成: RMSE=%.4f km (norm=%.6f)", val_rmse_real, val_rmse_norm)
        return

    if mode == "resume":
        checkpoint = opts.get("checkpoint") or find_latest_checkpoint()
        if checkpoint:
            trainer.load_checkpoint(checkpoint)
        else:
            logger.warning("未找到检查点，将从头开始。")

    trainer.train()


def main():
    print_banner()
    if not check_environment():
        print("\n❌ 环境检查失败，请先安装缺失依赖。")
        return

    create_training_directories()
    interactive_config()
    mode, options = get_training_mode()

    if not _prompt_bool("确认开始训练?", True):
        print("训练已取消。")
        return

    try:
        asyncio.run(start_training(mode, options))
    except KeyboardInterrupt:
        print("\n⏹️  用户终止。")


if __name__ == "__main__":
    main()
