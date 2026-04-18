"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): run_data_ablation.py
描述 (Description): 多源台账清洗与标签对齐消融实验引擎。
"""
import sys
from pathlib import Path

__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))
"""
【消融实验：多源台账清洗与标签对齐】
本脚本用于评估不同数据清洗策略与标签融合方案对系统性能的影响。
功能：
    * 验证多源台账标注策略（几何特征、账册数据、融合方案）的稳定性
    * 评估困难样本（端工况异常）采样比例对模型泛化能力的支持
操作方式：
    修改下方配置区的变量进行策略配置，执行测试并记录相关指标。
"""
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

# 步骤一：导入专用于数据控制验证的数据加载组件
from ablation_dataset import AblationDataset
from model_vit import BrakeShoeLifeModel
from path_config import VIT_LABELS_CSV, LOGS_DIR
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--strategy', type=str, default='fusion')
parser.add_argument('--ratio', type=float, default=0.2)
args, _ = parser.parse_known_args()

# =====================================================================
#                       【数据消融实验配置区】
# =====================================================================
# 实验3：标签构建方案消融
# 支持参数: 'geometry_only' (仅使用几何标线), 'ledger_only' (仅使用台账), 'fusion' (融合方案)
EXP_DATA_STRATEGY = args.strategy

# 实验4：困难样本（极端工况）比例控制
# 范围阈值: 0.0 到 1.0 (例如 0.2 代表包含 20% 异常特征样本)
EXP_HARD_RATIO = args.ratio
# =====================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics_log_path = os.path.join(str(LOGS_DIR), "ablation_data_metrics.csv")
    summary_log_path = os.path.join(str(LOGS_DIR), "ablation_data_summary.csv")
    os.makedirs(str(LOGS_DIR), exist_ok=True)
    print(f"数据模块评估测算初始化 | 匹配策略=[{EXP_DATA_STRATEGY}], 困难样本比例=[{EXP_HARD_RATIO}]")

    # 步骤二：实例化对照组标准载体类对象
    # 需确保 CSV 数据源已包含 ratio_geometry, ratio_ledger, ratio_fusion, 以及 Needs_Manual_Label 列
    try:
        dataset = AblationDataset(
            csv_file=VIT_LABELS_CSV,
            strategy=EXP_DATA_STRATEGY,
            hard_sample_ratio=EXP_HARD_RATIO
        )
        print(f"样本特征载入完成，当前实验有效样本数: {len(dataset)}")
    except Exception as e:
        print(f"数据集加载异常：文件元数据表中可能缺少对比实验所要求的字段。\n调试详情: {e}")
        print("说明：执行实验前，需完善 labels.csv 以包含相关对比字段。")
        return
    # 对 AblationDataset 返回的 numpy array 格式实施 transform 转换封装
    def custom_collate_fn(batch):
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        imgs = []
        labels = []
        for img_np, label in batch:
            if img_np is not None:
                imgs.append(transform(img_np))
                labels.append(torch.tensor(float(label), dtype=torch.float32))
        if len(imgs) == 0:
            return torch.empty(0), torch.empty(0)
        return torch.stack(imgs), torch.stack(labels)

    # 8:2 划分训练/验证集，避免训练集内溢露
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=custom_collate_fn)

    # 执行验证循环，使用基准模型控制变量以验证数据策略差异
    model = BrakeShoeLifeModel(freeze_encoder=True).to(device)
    criterion = nn.L1Loss() # MAE 用于直观反映数据集对基础精度的影响
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    epochs = 10
    if not os.path.exists(metrics_log_path):
        with open(metrics_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "strategy", "hard_ratio", "val_mae"
            ])
    if not os.path.exists(summary_log_path):
        with open(summary_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "strategy", "hard_ratio", "final_val_mae"
            ])
    for epoch in range(epochs):
        model.train()
        total_mae = 0.0
        valid_batches = 0
        for imgs, labels in train_loader:
            if len(imgs) == 0: continue
            imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_mae += loss.item() * imgs.size(0)
            valid_batches += imgs.size(0)

        # 验证集评估应当在未见过的数据上进行
        model.eval()
        val_mae = 0.0
        val_count = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                if len(imgs) == 0: continue
                imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_mae += loss.item() * imgs.size(0)
                val_count += imgs.size(0)

        if val_count > 0:
            epoch_val_mae = val_mae / val_count
            print(f"评估周期 [{epoch+1}/{epochs}] | 验证集 MAE: {epoch_val_mae:.4f}")
            with open(metrics_log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    EXP_DATA_STRATEGY,
                    EXP_HARD_RATIO,
                    f"{epoch_val_mae:.6f}",
                ])

    if val_count > 0:
        with open(summary_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                EXP_DATA_STRATEGY,
                EXP_HARD_RATIO,
                f"{epoch_val_mae:.6f}",
            ])

    print(f"当前参数组合运行完毕。配置 [{EXP_DATA_STRATEGY} | 难度 {EXP_HARD_RATIO}]，可抽取最终 MAE 指标绘图。")

if __name__ == '__main__':
    main()
