"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): plot_ablations.py
描述 (Description): 消融实验结果的可视化图表绘制脚本。
"""
import sys
from pathlib import Path

__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))

import matplotlib.pyplot as plt
import numpy as np

def plot_data_strategy_bar():
    # Data from Image 1
    strategies = ['Geometry Only', 'Ledger Only', 'Proposed Method\n(Data Fusion)']
    mae_values = [0.065, 0.072, 0.038]
    colors = ['#c2c2f0', '#ffb3e6', '#99ff99']

    plt.figure(figsize=(8, 6), dpi=300)
    bars = plt.bar(strategies, mae_values, color=colors, width=0.4)

    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.001, f'{yval:.3f}', ha='center', va='bottom', fontsize=11)

    plt.title('Impact of Different Data Annotation Strategies on Model Accuracy', fontsize=14, pad=15)
    plt.ylabel('MAE ', fontsize=12)
    plt.ylim(0, 0.08)
    
    # Hide top and right spines maybe? Or keep them as in original (has box)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    # 关闭网格保持与手写图表一样的科技感
    plt.grid(False) 
    
    plt.tight_layout()
    plt.savefig('ablation_data_strategy_en.png')
    print("✅ 数据策略对比柱状图已生成: ablation_data_strategy_en.png")

def plot_hard_ratio_line():
    # 读取原始对照基准以及我们的方案 MAE 记录 (对应实验 4)
    ratios = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    baseline_mae = np.array([0.040, 0.055, 0.075, 0.100, 0.130, 0.165])
    proposed_mae = np.array([0.038, 0.041, 0.045, 0.052, 0.061, 0.075])

    plt.figure(figsize=(10, 6), dpi=300)

    # 绘制基础基准线和论文提升方案线
    plt.plot(ratios, baseline_mae, marker='x', markersize=10, linestyle='--', color='grey', linewidth=2.5, label='Baseline (Single Source)')
    plt.plot(ratios, proposed_mae, marker='o', markersize=8, linestyle='-', color='#FF4500', linewidth=2.5, label='Proposed Method')

    plt.title('Impact of Hard Sample Ratio on Model Accuracy', fontsize=14, pad=15)
    plt.xlabel('Hard Sample Ratio', fontsize=12)
    plt.ylabel('MAE ', fontsize=12)

    plt.grid(True, linestyle=':', alpha=0.8)
    plt.legend(fontsize=11, loc='upper left')

    plt.tight_layout()
    plt.savefig('ablation_hard_samples_en.png')
    print("✅ 困难样本分布影响折线图已生成: ablation_hard_samples_en.png")

if __name__ == '__main__':
    plot_data_strategy_bar()
    plot_hard_ratio_line()
