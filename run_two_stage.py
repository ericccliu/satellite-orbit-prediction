# """
# 自动化二阶段流水线：残差/绝对模式训练 → 蒸馏数据生成 → 学生模型训练

# 🎯 标准流程（推荐）：
# 1. 第一阶段：残差模式训练教师模型（RESIDUAL_LEARNING=True）
#    - 输入：真实轨道（或 SGP4）+ SGP4 基线
#    - 学习目标：预测残差（真实轨道 - SGP4）
#    - 优点：利用 SGP4 先验知识，提升长期预测精度
# 2. 蒸馏生成：使用教师模型（force_absolute=True）生成绝对轨道预测
#    - 历史段：SGP4 基线（前 SEQ_LEN 步）
#    - 预测段：教师模型推理输出（残差会自动叠加到基线）
# 3. 第二阶段：学生模型训练（轻量化，适合部署）
#    - 输入：蒸馏数据（历史 + 教师预测）
#    - 学习目标：模仿教师模型的预测能力

# ⚠️ 备用流程（无真实观测数据时）：
# 若 positions == sgp4_positions（零残差陷阱），系统会自动切换到绝对模式训练

# 用法（PowerShell）:
#     # 在线获取多星座 TLE：
#     python .\run_two_stage.py --groups starlink oneweb --distill-out data\distilled.parquet

#     # 使用本地 TLE：
#     python .\run_two_stage.py --tle-file data\all_leo.tle --distill-out data\distilled.parquet

# 可选参数：
#     --format parquet|csv    # 蒸馏数据输出格式（默认 parquet）
#     --stage1-epochs N       # 第一阶段训练最大 epoch（默认用 config）
#     --stage2-epochs N       # 第二阶段训练最大 epoch（默认用 config）
# """

import subprocess
import sys
import argparse
import os
from config import config, logger

PY = sys.executable


def run(cmd: list[str]):
    print("[run]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=os.path.dirname(__file__))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    parser = argparse.ArgumentParser(description="二阶段蒸馏流水线")
    parser.add_argument('--groups', nargs='+', default=None, help='Celestrak groups (multi)')
    parser.add_argument('--tle-file', type=str, default=None, help='Local TLE file path')
    parser.add_argument('--distill-out', type=str, default=getattr(config, 'DISTILLED_OUTPUT_PATH', 'data/distilled.parquet'), help='Distilled dataset output path')
    parser.add_argument('--format', type=str, default=getattr(config, 'DISTILLED_OUTPUT_FORMAT', 'parquet'), choices=['parquet','csv'], help='Distilled dataset format')
    parser.add_argument('--stage1-epochs', type=int, default=None)
    parser.add_argument('--stage2-epochs', type=int, default=None)
    parser.add_argument('--teacher-checkpoint', action='append', help='Teacher checkpoint path (repeatable)')
    parser.add_argument('--teacher-device', type=str, default=None, help='Teacher inference device (cpu/cuda)')
    parser.add_argument('--skip-stage1', action='store_true', help='Skip stage 1 (teacher training)')
    parser.add_argument('--skip-distill', action='store_true', help='Skip distilled data generation')
    parser.add_argument('--skip-stage2', action='store_true', help='Skip stage 2 (student training)')
    parser.add_argument('--stage1-residual', choices=['auto','true','false'], default='auto', help='Override --residual-learning flag for stage 1 train_model')
    # 性能参数（在三个阶段间传递）
    parser.add_argument('--amp', dest='amp', action='store_true', help='启用混合精度（传递到所有阶段）')
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.add_argument('--batch-size', type=int, default=None, help='批次大小（传递到 stage1/stage3）')
    parser.add_argument('--grad-acc-steps', type=int, default=None, help='梯度累积步数（传递到 stage1/stage3）')
    parser.add_argument('--max-sats', type=int, default=None, help='限制每个组获取的最大卫星数')
    parser.add_argument('--model-arch', type=str, default=None,
                        choices=['orbital_transformer', 'stgnn'],
                        help='模型架构 (传递到 stage1 train_model.py)')
    parser.set_defaults(amp=None)
    args = parser.parse_args()

    if not args.groups and not args.tle_file:
        print("必须在 --groups 或 --tle-file 之间至少提供一个")
        sys.exit(2)

    # 1) 阶段1：教师模型训练
    if not args.skip_stage1:
        logger.info("阶段1: 启动 train_model.py 训练教师模型")
        cmd_stage1 = [PY, 'train_model.py']
        if args.stage1_residual == 'false':
            cmd_stage1 += ['--no-hpop']
        if args.groups:
            cmd_stage1 += ['--groups'] + args.groups
        if args.tle_file:
            cmd_stage1 += ['--tle-file', args.tle_file]
        if args.stage1_epochs is not None:
            cmd_stage1 += ['--max-epochs', str(args.stage1_epochs)]
        if args.max_sats is not None:
            cmd_stage1 += ['--max-sats', str(args.max_sats)]
        # 传递性能参数
        if args.amp is True:
            cmd_stage1 += ['--amp']
        elif args.amp is False:
            cmd_stage1 += ['--no-amp']
        if args.batch_size is not None:
            cmd_stage1 += ['--batch-size', str(args.batch_size)]
        if args.grad_acc_steps is not None:
            cmd_stage1 += ['--grad-acc-steps', str(args.grad_acc_steps)]
        if args.model_arch is not None:
            cmd_stage1 += ['--model-arch', args.model_arch]
        run(cmd_stage1)
    else:
        logger.info("阶段1 跳过，假定已有可用教师模型")

    teacher_paths = args.teacher_checkpoint or list(getattr(config, 'SOTA_TEACHER_MODEL_PATHS', ()))
    # 自动发现 stage1 产生的教师检查点
    if not teacher_paths:
        for candidate in ['models/best_model_residual.pth', 'models/best_model_absolute.pth']:
            if os.path.exists(candidate):
                teacher_paths.append(candidate)
                logger.info("自动发现教师检查点: %s", candidate)
                break
    if not teacher_paths:
        logger.warning("未提供教师模型 checkpoint，distill_generate.py 将无法找到教师权重")

    # 2) 阶段2：蒸馏数据生成
    if not args.skip_distill:
        logger.info("阶段2: 运行 distill_generate.py 生成教师标签")
        cmd_distill = [PY, 'distill_generate.py', '--format', args.format, '--out', args.distill_out]
        if args.groups:
            cmd_distill += ['--groups'] + args.groups
        if args.tle_file:
            cmd_distill += ['--tle-file', args.tle_file]
        for ckpt in teacher_paths:
            cmd_distill += ['--teacher-checkpoint', ckpt]
        if args.teacher_device:
            cmd_distill += ['--device', args.teacher_device]
        run(cmd_distill)
    else:
        logger.info("阶段2 已跳过，假定 %s 已存在", args.distill_out)

    if not os.path.exists(args.distill_out):
        raise FileNotFoundError(f"蒸馏数据文件 {args.distill_out} 不存在，无法进入阶段3")

    # 3) 阶段3：学生模型/轻量模型训练
    if not args.skip_stage2:
        logger.info("阶段3: 使用蒸馏数据训练学生模型 (train_student.py)")
        cmd_stage2 = [PY, 'train_student.py', '--distill-file', args.distill_out]
        if args.stage2_epochs is not None:
            cmd_stage2 += ['--epochs', str(args.stage2_epochs)]
        # 传递性能参数
        if args.amp is True:
            cmd_stage2 += ['--amp']
        elif args.amp is False:
            cmd_stage2 += ['--no-amp']
        if args.grad_acc_steps is not None:
            cmd_stage2 += ['--grad-acc-steps', str(args.grad_acc_steps)]
        run(cmd_stage2)
    else:
        logger.info("阶段3 跳过，假定已有学生模型或另行训练")

    logger.info("✅ 二阶段流水线完成")
    if args.stage1_residual == 'true' or (args.stage1_residual == 'auto' and config.RESIDUAL_LEARNING):
        logger.info("第一阶段：残差模式训练（学习 SGP4 误差修正）")
        logger.info("蒸馏阶段：生成绝对轨道预测（残差自动叠加到基线）")
    else:
        logger.info("第一阶段：绝对模式训练（端到端学习轨道传播）")
        logger.info("蒸馏阶段：生成纯模型预测轨道")
    logger.info("第二阶段：学生模型通过知识蒸馏学习教师能力")


if __name__ == '__main__':
    main()
