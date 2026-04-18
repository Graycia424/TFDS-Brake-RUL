"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): plot_loss.py
描述 (Description): 离线损失函数对比图与拟合曲线可视化脚本。
"""

import sys
from pathlib import Path

__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))
import pandas as pd
import matplotlib.pyplot as plt

import os

def plot_training_loss():
    roi_log = 'logs/train_vit_metrics.csv'
    full_log = 'logs/train_vit_full_metrics.csv'
    
    plt.figure(figsize=(10, 6))
    
    if os.path.exists(roi_log):
        df_roi = pd.read_csv(roi_log)
        plt.plot(df_roi['epoch'], df_roi['train_loss'], label='Proposed Method (ROI): Train Loss', color='#FF4500', linestyle='-')
        plt.plot(df_roi['epoch'], df_roi['val_loss'], label='Proposed Method (ROI): Val Loss', color='#FF4500', linestyle='--')
        
    if os.path.exists(full_log):
        df_full = pd.read_csv(full_log)
        plt.plot(df_full['epoch'], df_full['train_loss'], label='Baseline Method (Full): Train Loss', color='blue', linestyle='-')
        plt.plot(df_full['epoch'], df_full['val_loss'], label='Baseline Method (Full): Val Loss', color='blue', linestyle='--')
        
    plt.title('Training Loss Decay: ROI vs Full Image', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MAE Loss', fontsize=12)
    
    # 标记出整个网络学习率衰减以及深层全参解冻(Fine-tune)的节点
    plt.axvline(x=10, color='gray', linestyle=':', label='Unfreeze Backbone (Fine-tune)')
    
    plt.legend(fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.8)
    plt.tight_layout()
    
    save_path = 'training_loss_comparison.png'
    plt.savefig(save_path, dpi=300)
    print(f"✅ 包含原始抖动数据的损失函数对照折线图已导出，请查看: {save_path}")
    plt.show()

if __name__ == '__main__':
    plot_training_loss()
