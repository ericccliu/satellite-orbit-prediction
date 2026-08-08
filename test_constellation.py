"""
星座预测快速测试脚本
快速验证整个预测流程是否正常工作
"""

import os
import subprocess
import sys
from pathlib import Path
from config import logger

def run_command(cmd, description):
    """运行命令并打印结果"""
    logger.info(f"\n{'='*80}")
    logger.info(f"🧪 {description}")
    logger.info(f"{'='*80}")
    logger.info(f"命令: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        logger.info(f"✅ {description} - 成功")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} - 失败")
        logger.error(f"错误: {e}")
        return False

def run_constellation_prediction():
    """测试星座预测流程"""
    
    logger.info("\n" + "="*80)
    logger.info("🚀 星座预测功能测试")
    logger.info("="*80)
    
    # 创建输出目录
    output_dir = Path("results/test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 测试 1: 小规模预测（Starlink 10颗）
    test1 = run_command(
        [
            sys.executable, "predict_constellation.py",
            "--groups", "starlink",
            "--max-sats", "10",
            "--batch-size", "5",
            "--horizon", "24",
            "--output", "results/test/starlink_10.parquet",
            "--device", "cuda"
        ],
        "测试 1: 小规模预测 (10 颗卫星)"
    )
    
    if not test1:
        logger.error("❌ 测试 1 失败，终止后续测试")
        return False
    
    # 测试 2: 分析结果
    output_path = output_dir / "starlink_10.parquet"
    if output_path.exists():
        import pandas as pd

        if pd.read_parquet(output_path).empty:
            logger.error("预测命令成功但结果文件为空")
            return False
        test2 = run_command(
            [
                sys.executable, "analyze_constellation.py",
                "results/test/starlink_10.parquet"
            ],
            "测试 2: 分析预测结果"
        )
        
        if not test2:
            logger.warning("⚠️  测试 2 失败，但预测功能正常")
    else:
        logger.error("❌ 预测结果文件不存在")
        return False
    
    # 测试 3: 中等规模（50颗）
    test3 = run_command(
        [
            sys.executable, "predict_constellation.py",
            "--groups", "starlink",
            "--max-sats", "50",
            "--batch-size", "10",
            "--model", "residual",
            "--output", "results/test/starlink_50.parquet"
        ],
        "测试 3: 中等规模预测 (50 颗卫星)"
    )
    
    # 测试 4: 绝对模式对比
    test4 = run_command(
        [
            sys.executable, "predict_constellation.py",
            "--groups", "starlink",
            "--max-sats", "20",
            "--model", "absolute",
            "--output", "results/test/starlink_absolute.parquet"
        ],
        "测试 4: 绝对模式预测对比"
    )
    
    # 汇总结果
    logger.info("\n" + "="*80)
    logger.info("📊 测试结果汇总")
    logger.info("="*80)
    
    tests = [
        ("小规模预测 (10 颗)", test1),
        ("结果分析", test2 if 'test2' in locals() else False),
        ("中等规模 (50 颗)", test3),
        ("绝对模式对比", test4)
    ]
    
    passed = sum(1 for _, result in tests if result)
    total = len(tests)
    
    for name, result in tests:
        status = "✅" if result else "❌"
        logger.info(f"  {status} {name}")
    
    logger.info(f"\n通过: {passed}/{total} ({passed/total*100:.1f}%)")
    
    if passed == total:
        logger.info("\n🎉 所有测试通过！星座预测功能正常。")
        logger.info("\n下一步建议:")
        logger.info("  1. 测试完整星座: python predict_constellation.py --groups oneweb")
        logger.info("  2. 生成分析报告: python analyze_constellation.py results/test/starlink_50.parquet --full-report")
        logger.info("  3. 查看使用指南: CONSTELLATION_PREDICTION_GUIDE.md")
        return True
    else:
        logger.warning(f"\n⚠️  部分测试失败 ({total-passed} 项)")
        return False


def test_constellation_prediction():
    """Opt-in live integration test; excluded from the offline default suite."""
    if os.getenv("RUN_LIVE_CONSTELLATION_TESTS") != "1":
        import pytest

        pytest.skip("set RUN_LIVE_CONSTELLATION_TESTS=1 to run network/GPU integration")
    assert run_constellation_prediction()

if __name__ == "__main__":
    success = run_constellation_prediction()
    sys.exit(0 if success else 1)
