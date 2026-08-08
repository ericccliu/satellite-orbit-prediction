"""
星座预测结果分析脚本

功能：
1. 加载星座预测结果
2. 生成统计报告
3. 可视化误差分布
4. 导出轨道参数分析
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

from config import logger


class ConstellationAnalyzer:
    """星座预测结果分析器"""
    
    def __init__(self, results_file: str):
        """
        初始化分析器
        
        Args:
            results_file: 预测结果文件路径
        """
        self.results_file = Path(results_file)
        self.results = None
        
        if not self.results_file.exists():
            raise FileNotFoundError(f"结果文件不存在: {results_file}")
        
        self._load_results()
    
    def _load_results(self):
        """加载预测结果"""
        logger.info(f"📂 加载预测结果: {self.results_file}")
        
        if self.results_file.suffix == '.parquet':
            self.results = pd.read_parquet(self.results_file)
        elif self.results_file.suffix == '.csv':
            self.results = pd.read_csv(self.results_file)
            # 反序列化JSON列
            for col in ['predicted_positions', 'predicted_velocities', 'timestamps']:
                if col in self.results.columns:
                    self.results[col] = self.results[col].apply(
                        lambda x: json.loads(x) if pd.notna(x) else None
                    )
        elif self.results_file.suffix == '.json':
            self.results = pd.read_json(self.results_file, orient='records')
        else:
            raise ValueError(f"不支持的文件格式: {self.results_file.suffix}")
        
        logger.info(f"✅ 成功加载 {len(self.results)} 颗卫星的预测结果")
    
    def print_summary(self):
        """打印汇总统计"""
        print("\n" + "=" * 80)
        print("📊 星座预测结果汇总")
        print("=" * 80)
        
        total = len(self.results)
        
        if 'position_rmse_km' not in self.results.columns:
            print(f"\n总卫星数: {total}")
            print("⚠️  结果中缺少 RMSE 数据")
            print("=" * 80)
            return
        
        valid = self.results['position_rmse_km'].notna().sum()
        
        print(f"\n总卫星数: {total}")
        print(f"有效预测: {valid} ({valid/total*100:.1f}%)")
        
        if valid > 0:
            rmse_data = self.results['position_rmse_km'].dropna()
            
            print(f"\n位置预测精度统计:")
            print(f"  平均 RMSE: {rmse_data.mean():.3f} km")
            print(f"  中位数 RMSE: {rmse_data.median():.3f} km")
            print(f"  标准差: {rmse_data.std():.3f} km")
            print(f"  最小值: {rmse_data.min():.3f} km")
            print(f"  最大值: {rmse_data.max():.3f} km")
            print(f"  25分位: {rmse_data.quantile(0.25):.3f} km")
            print(f"  75分位: {rmse_data.quantile(0.75):.3f} km")
            
            # 精度等级分布
            print(f"\n精度等级分布:")
            excellent = (rmse_data < 10).sum()
            good = ((rmse_data >= 10) & (rmse_data < 50)).sum()
            acceptable = ((rmse_data >= 50) & (rmse_data < 100)).sum()
            poor = (rmse_data >= 100).sum()
            
            print(f"  优秀 (<10 km): {excellent} ({excellent/valid*100:.1f}%)")
            print(f"  良好 (10-50 km): {good} ({good/valid*100:.1f}%)")
            print(f"  可接受 (50-100 km): {acceptable} ({acceptable/valid*100:.1f}%)")
            print(f"  较差 (>100 km): {poor} ({poor/valid*100:.1f}%)")
            
            # 速度精度
            if 'velocity_rmse_km_s' in self.results.columns:
                vel_data = self.results['velocity_rmse_km_s'].dropna()
                if len(vel_data) > 0:
                    print(f"\n速度预测精度统计:")
                    print(f"  平均 RMSE: {vel_data.mean():.6f} km/s")
                    print(f"  中位数 RMSE: {vel_data.median():.6f} km/s")
                    print(f"  标准差: {vel_data.std():.6f} km/s")
        
        print("=" * 80)
    
    def plot_error_distribution(self, output_file: Optional[str] = None):
        """绘制误差分布图"""
        if 'position_rmse_km' not in self.results.columns:
            logger.warning("⚠️  结果中缺少 RMSE 数据，无法绘制")
            return
        
        valid_data = self.results.dropna(subset=['position_rmse_km'])
        
        if len(valid_data) == 0:
            logger.warning("⚠️  无有效数据可绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('星座预测误差分布分析', fontsize=16, fontweight='bold')
        
        rmse_data = valid_data['position_rmse_km']
        
        # 1. RMSE 直方图
        ax1 = axes[0, 0]
        ax1.hist(rmse_data, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axvline(rmse_data.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {rmse_data.mean():.2f} km')
        ax1.axvline(rmse_data.median(), color='orange', linestyle='--', linewidth=2, 
                   label=f'Median: {rmse_data.median():.2f} km')
        ax1.set_xlabel('Position RMSE (km)', fontsize=12)
        ax1.set_ylabel('Satellite Count', fontsize=12)
        ax1.set_title('Position Error Histogram', fontsize=13)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. RMSE 箱线图
        ax2 = axes[0, 1]
        bp = ax2.boxplot([rmse_data], labels=['Position RMSE'], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        ax2.set_ylabel('RMSE (km)', fontsize=12)
        ax2.set_title('Position Error Boxplot', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. 累积分布函数 (CDF)
        ax3 = axes[1, 0]
        sorted_rmse = np.sort(rmse_data)
        cdf = np.arange(1, len(sorted_rmse) + 1) / len(sorted_rmse)
        ax3.plot(sorted_rmse, cdf * 100, linewidth=2, color='green')
        ax3.axhline(50, color='red', linestyle='--', alpha=0.5, label='50%')
        ax3.axhline(90, color='orange', linestyle='--', alpha=0.5, label='90%')
        ax3.axhline(95, color='purple', linestyle='--', alpha=0.5, label='95%')
        ax3.set_xlabel('Position RMSE (km)', fontsize=12)
        ax3.set_ylabel('Cumulative Percentage (%)', fontsize=12)
        ax3.set_title('Cumulative Distribution Function (CDF)', fontsize=13)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 速度误差分布（如果有）
        ax4 = axes[1, 1]
        if 'velocity_rmse_km_s' in valid_data.columns:
            vel_data = valid_data['velocity_rmse_km_s'].dropna()
            if len(vel_data) > 0:
                ax4.hist(vel_data, bins=50, color='coral', alpha=0.7, edgecolor='black')
                ax4.axvline(vel_data.mean(), color='red', linestyle='--', linewidth=2, 
                           label=f'Mean: {vel_data.mean():.6f} km/s')
                ax4.set_xlabel('Velocity RMSE (km/s)', fontsize=12)
                ax4.set_ylabel('Satellite Count', fontsize=12)
                ax4.set_title('Velocity Error Histogram', fontsize=13)
                ax4.legend()
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'No Velocity Data', ha='center', va='center', fontsize=14)
                ax4.axis('off')
        else:
            ax4.text(0.5, 0.5, 'No Velocity Data', ha='center', va='center', fontsize=14)
            ax4.axis('off')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            logger.info(f"💾 误差分布图已保存: {output_file}")
        else:
            plt.show()
        
        plt.close()
    
    def export_worst_cases(self, top_n: int = 10, output_file: Optional[str] = None):
        """导出预测最差的案例"""
        if 'position_rmse_km' not in self.results.columns:
            logger.warning("⚠️  结果中缺少 RMSE 数据，无法导出最差案例")
            return None
        
        valid_data = self.results.dropna(subset=['position_rmse_km'])
        worst = valid_data.nlargest(top_n, 'position_rmse_km')
        
        print(f"\n🔴 预测误差最大的 {top_n} 颗卫星:")
        print("-" * 80)
        for idx, row in worst.iterrows():
            print(f"  {row['satellite_id']}: RMSE = {row['position_rmse_km']:.3f} km")
        
        if output_file:
            worst[['satellite_id', 'position_rmse_km', 'velocity_rmse_km_s']].to_csv(
                output_file, index=False
            )
            logger.info(f"💾 最差案例已导出: {output_file}")
        
        return worst
    
    def export_best_cases(self, top_n: int = 10, output_file: Optional[str] = None):
        """导出预测最好的案例"""
        if 'position_rmse_km' not in self.results.columns:
            logger.warning("⚠️  结果中缺少 RMSE 数据，无法导出最佳案例")
            return None
        
        valid_data = self.results.dropna(subset=['position_rmse_km'])
        best = valid_data.nsmallest(top_n, 'position_rmse_km')
        
        print(f"\n🟢 预测误差最小的 {top_n} 颗卫星:")
        print("-" * 80)
        for idx, row in best.iterrows():
            print(f"  {row['satellite_id']}: RMSE = {row['position_rmse_km']:.3f} km")
        
        if output_file:
            best[['satellite_id', 'position_rmse_km', 'velocity_rmse_km_s']].to_csv(
                output_file, index=False
            )
            logger.info(f"💾 最佳案例已导出: {output_file}")
        
        return best
    
    def export_statistics_report(self, output_file: str):
        """导出详细统计报告"""
        if 'position_rmse_km' not in self.results.columns:
            logger.warning("⚠️  结果中缺少 RMSE 数据，无法生成统计报告")
            return
        
        valid_data = self.results.dropna(subset=['position_rmse_km'])
        
        report = {
            'total_satellites': len(self.results),
            'valid_predictions': len(valid_data),
            'success_rate': len(valid_data) / len(self.results) * 100,
            'position_rmse': {
                'mean': float(valid_data['position_rmse_km'].mean()),
                'median': float(valid_data['position_rmse_km'].median()),
                'std': float(valid_data['position_rmse_km'].std()),
                'min': float(valid_data['position_rmse_km'].min()),
                'max': float(valid_data['position_rmse_km'].max()),
                'q25': float(valid_data['position_rmse_km'].quantile(0.25)),
                'q75': float(valid_data['position_rmse_km'].quantile(0.75)),
            }
        }
        
        if 'velocity_rmse_km_s' in valid_data.columns:
            vel_data = valid_data['velocity_rmse_km_s'].dropna()
            if len(vel_data) > 0:
                report['velocity_rmse'] = {
                    'mean': float(vel_data.mean()),
                    'median': float(vel_data.median()),
                    'std': float(vel_data.std()),
                    'min': float(vel_data.min()),
                    'max': float(vel_data.max()),
                }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"💾 统计报告已导出: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="星座预测结果分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析预测结果
  python analyze_constellation.py results/starlink_pred.parquet
  
  # 生成误差分布图
  python analyze_constellation.py results/starlink_pred.parquet --plot --plot-output figures/error_dist.png
  
  # 导出最差/最佳案例
  python analyze_constellation.py results/starlink_pred.parquet --worst 20 --best 20
  
  # 生成完整报告
  python analyze_constellation.py results/starlink_pred.parquet --plot --worst 10 --best 10 --report analysis/report.json
        """
    )
    
    parser.add_argument(
        'results_file',
        help='预测结果文件路径 (.parquet/.csv/.json)'
    )
    
    parser.add_argument(
        '--worst',
        type=int,
        default=0,
        help='导出预测最差的 N 颗卫星'
    )
    
    parser.add_argument(
        '--best',
        type=int,
        default=0,
        help='导出预测最好的 N 颗卫星'
    )
    
    parser.add_argument(
        '--plot',
        action='store_true',
        help='生成误差分布图'
    )
    
    parser.add_argument(
        '--plot-output',
        help='误差分布图输出路径'
    )
    
    parser.add_argument(
        '--report',
        help='导出统计报告到 JSON 文件'
    )
    
    parser.add_argument(
        '--output-dir',
        default='analysis',
        help='输出目录（用于导出案例）'
    )
    
    args = parser.parse_args()
    
    # 创建分析器
    analyzer = ConstellationAnalyzer(args.results_file)
    
    # 打印汇总统计
    analyzer.print_summary()
    
    # 生成误差分布图
    if args.plot:
        output = args.plot_output or (Path(args.output_dir) / 'error_distribution.png')
        if isinstance(output, Path):
            output.parent.mkdir(parents=True, exist_ok=True)
        analyzer.plot_error_distribution(str(output))
    
    # 导出最差案例
    if args.worst > 0:
        output = Path(args.output_dir) / 'worst_cases.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        analyzer.export_worst_cases(args.worst, str(output))
    
    # 导出最佳案例
    if args.best > 0:
        output = Path(args.output_dir) / 'best_cases.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        analyzer.export_best_cases(args.best, str(output))
    
    # 导出统计报告
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        analyzer.export_statistics_report(str(report_path))
    
    print("\n✅ 分析完成")


if __name__ == '__main__':
    main()
