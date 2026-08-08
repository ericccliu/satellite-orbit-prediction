"""
星座预测工作流脚本
提供常见场景的一键式解决方案
"""

import argparse
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from config import logger


class ConstellationWorkflow:
    """星座预测工作流管理器"""
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def run_command(self, cmd):
        """执行命令"""
        logger.info(f"🔧 执行: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ 命令失败: {e}")
            return False
    
    def workflow_quick_test(self, group: str = "starlink", max_sats: int = 50):
        """快速测试工作流"""
        logger.info("\n" + "="*80)
        logger.info(f"🧪 快速测试工作流: {group} (前 {max_sats} 颗)")
        logger.info("="*80)
        
        output_file = self.output_dir / f"{group}_test_{self.timestamp}.parquet"
        
        # 步骤 1: 预测
        if not self.run_command([
            sys.executable, "predict_constellation.py",
            "--groups", group,
            "--max-sats", str(max_sats),
            "--batch-size", "20",
            "--output", str(output_file)
        ]):
            return False
        
        # 步骤 2: 分析
        if not self.run_command([
            sys.executable, "analyze_constellation.py",
            str(output_file),
            "--plot"
        ]):
            logger.warning("⚠️  分析失败，但预测已完成")
        
        logger.info(f"\n✅ 快速测试完成！结果: {output_file}")
        return True
    
    def workflow_full_constellation(self, group: str, model: str = "residual"):
        """完整星座预测工作流"""
        logger.info("\n" + "="*80)
        logger.info(f"🌐 完整星座预测: {group} ({model} 模型)")
        logger.info("="*80)
        
        output_file = self.output_dir / f"{group}_full_{model}_{self.timestamp}.parquet"
        analysis_dir = self.output_dir / f"{group}_analysis_{self.timestamp}"
        
        # 步骤 1: 预测
        logger.info("\n📡 步骤 1/3: 执行预测...")
        if not self.run_command([
            sys.executable, "predict_constellation.py",
            "--groups", group,
            "--model", model,
            "--batch-size", "200",
            "--output", str(output_file)
        ]):
            return False
        
        # 步骤 2: 生成完整报告
        logger.info("\n📊 步骤 2/3: 生成分析报告...")
        if not self.run_command([
            sys.executable, "analyze_constellation.py",
            str(output_file),
            "--full-report",
            "--output-dir", str(analysis_dir)
        ]):
            logger.warning("⚠️  报告生成失败")
        
        logger.info(f"\n✅ 完整预测完成！")
        logger.info(f"   预测结果: {output_file}")
        logger.info(f"   分析报告: {analysis_dir}")
        return True
    
    def workflow_model_comparison(self, group: str, max_sats: int = 100):
        """模型对比工作流"""
        logger.info("\n" + "="*80)
        logger.info(f"⚖️  模型对比工作流: {group} (前 {max_sats} 颗)")
        logger.info("="*80)
        
        models = ["residual", "absolute"]
        results = {}
        
        for model in models:
            output_file = self.output_dir / f"{group}_{model}_cmp_{self.timestamp}.parquet"
            
            logger.info(f"\n🔬 预测 ({model} 模型)...")
            if self.run_command([
                sys.executable, "predict_constellation.py",
                "--groups", group,
                "--max-sats", str(max_sats),
                "--model", model,
                "--batch-size", "50",
                "--output", str(output_file)
            ]):
                results[model] = output_file
                
                # 分析
                logger.info(f"\n📊 分析 ({model} 模型)...")
                self.run_command([
                    sys.executable, "analyze_constellation.py",
                    str(output_file)
                ])
        
        if len(results) == len(models):
            logger.info("\n✅ 模型对比完成！")
            logger.info("结果文件:")
            for model, path in results.items():
                logger.info(f"  {model}: {path}")
            return True
        else:
            logger.warning("⚠️  部分模型预测失败")
            return False
    
    def workflow_multi_constellation(self, groups: list, max_sats: int = None):
        """多星座联合预测工作流"""
        logger.info("\n" + "="*80)
        logger.info(f"🌍 多星座联合预测: {', '.join(groups)}")
        logger.info("="*80)
        
        output_file = self.output_dir / f"multi_constellation_{self.timestamp}.parquet"
        
        cmd = [
            sys.executable, "predict_constellation.py",
            "--groups"
        ] + groups + [
            "--batch-size", "150",
            "--output", str(output_file)
        ]
        
        if max_sats:
            cmd.extend(["--max-sats", str(max_sats)])
        
        logger.info("\n📡 执行预测...")
        if not self.run_command(cmd):
            return False
        
        logger.info("\n📊 生成分析...")
        analysis_dir = self.output_dir / f"multi_analysis_{self.timestamp}"
        self.run_command([
            sys.executable, "analyze_constellation.py",
            str(output_file),
            "--full-report",
            "--output-dir", str(analysis_dir)
        ])
        
        logger.info(f"\n✅ 多星座预测完成！")
        logger.info(f"   结果: {output_file}")
        logger.info(f"   分析: {analysis_dir}")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="星座预测工作流",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
工作流模式:

1. quick-test (快速测试)
   python workflow_constellation.py quick-test --group starlink --max-sats 50
   
2. full (完整星座预测)
   python workflow_constellation.py full --group oneweb --model residual
   
3. compare (模型对比)
   python workflow_constellation.py compare --group starlink --max-sats 100
   
4. multi (多星座联合)
   python workflow_constellation.py multi --groups starlink oneweb iridium-next
        """
    )
    
    parser.add_argument(
        'workflow',
        choices=['quick-test', 'full', 'compare', 'multi'],
        help='工作流类型'
    )
    
    parser.add_argument(
        '--group',
        default='starlink',
        help='星座组名称（单个）'
    )
    
    parser.add_argument(
        '--groups',
        nargs='+',
        help='星座组列表（多个，用于 multi 模式）'
    )
    
    parser.add_argument(
        '--model',
        choices=['residual', 'absolute', 'residual_simplified', 'absolute_simplified'],
        default='residual',
        help='模型类型'
    )
    
    parser.add_argument(
        '--max-sats',
        type=int,
        help='限制卫星数量'
    )
    
    parser.add_argument(
        '--output-dir',
        default='results',
        help='输出目录'
    )
    
    args = parser.parse_args()
    
    workflow = ConstellationWorkflow(output_dir=args.output_dir)
    
    success = False
    
    if args.workflow == 'quick-test':
        max_sats = args.max_sats or 50
        success = workflow.workflow_quick_test(args.group, max_sats)
    
    elif args.workflow == 'full':
        success = workflow.workflow_full_constellation(args.group, args.model)
    
    elif args.workflow == 'compare':
        max_sats = args.max_sats or 100
        success = workflow.workflow_model_comparison(args.group, max_sats)
    
    elif args.workflow == 'multi':
        groups = args.groups or ['starlink', 'oneweb']
        success = workflow.workflow_multi_constellation(groups, args.max_sats)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
