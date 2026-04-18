"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): run_vit_ablation.py
描述 (Description): ViT 网络架构、损失函数等不同策略的消融实验对比引擎。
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
【消融实验：ViT网络架构与训练策略】
本脚本用于对比不同回归头设计、损失函数和编码器冻结策略对性能的影响。
功能：
    * 验证ViT回归头设计（sigmoid head、relu head、linear head）对拟合精度的支持
    * 评估损失函数选择（MAE、MSE、Smooth L1、Huber）如何影响鲁棒性
    * 对比编码器冻结策略的泛化能力
操作方式：
    修改下方配置区的参数，切换不同的消融实验方案。
"""
import os
import csv
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

# 步骤一：导入消融实验所依赖的模型构造组件及评估模块
from ablation_vit_model import (
    ViTRegressionAblation,
    get_loss_function,
    evaluate_oob_rate
)
from path_config import VIT_IMAGES_DIR, VIT_LABELS_CSV, LOGS_DIR
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--head', type=str, default='sigmoid')
parser.add_argument('--loss', type=str, default='smooth_l1')
parser.add_argument('--freeze', type=str, default='proposed')
args, _ = parser.parse_known_args()
# =====================================================================
#                       【模型消融实验配置区】
# =====================================================================
# 实验5：回归头消融 (支持: 'linear', 'relu', 'sigmoid')
EXP_HEAD_TYPE = args.head

# 实验6：损失函数消融 (支持: 'mse', 'mae', 'smooth_l1', 'huber')
EXP_LOSS_TYPE = args.loss

# 实验7：冻结策略消融 (支持: 'full_finetune', 'shallow_freeze', 'proposed')
EXP_FREEZE_STRATEGY = args.freeze

# 模型权重保存名称附加参数后缀，避免覆盖
experiment_name = f"vit_{EXP_HEAD_TYPE}_{EXP_LOSS_TYPE}_{EXP_FREEZE_STRATEGY}.pth"
save_path = os.path.join(os.path.dirname(VIT_IMAGES_DIR), experiment_name)
metrics_log_path = os.path.join(str(LOGS_DIR), "ablation_vit_metrics.csv")
summary_log_path = os.path.join(str(LOGS_DIR), "ablation_vit_summary.csv")
os.makedirs(str(LOGS_DIR), exist_ok=True)
# =====================================================================
# 基础配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 4
epochs = 30  # 消融实验建议 epoch 可以稍微少一点看走势，比如 30
lr = 5e-5

# 继承并实现基础数据集解析逻辑
class BrakeShoeDemoDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = str(img_dir)
        self.transform = transform
        self.data = []
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if float(row["remain_ratio"]) != -1.0:
                    self.data.append(row)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        row = self.data[idx]
        img_path = os.path.join(self.img_dir, row["filename"])
        image = Image.open(img_path).convert("RGB")
        label = float(row["remain_ratio"])
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)
# æ•°æ®å¢å¼º
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
# 8:2 åˆ’åˆ†è®­ç»ƒ/éªŒè¯é›†ï¼Œé¿å…è®­ç»ƒé›†è‡ªæµ?
base_dataset = BrakeShoeDemoDataset(VIT_LABELS_CSV, VIT_IMAGES_DIR, transform=None)
indices = torch.randperm(len(base_dataset), generator=torch.Generator().manual_seed(42)).tolist()
split_idx = int(0.8 * len(indices))
train_indices = indices[:split_idx]
val_indices = indices[split_idx:]
train_dataset = Subset(BrakeShoeDemoDataset(VIT_LABELS_CSV, VIT_IMAGES_DIR, transform=train_transform), train_indices)
val_dataset = Subset(BrakeShoeDemoDataset(VIT_LABELS_CSV, VIT_IMAGES_DIR, transform=val_transform), val_indices)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 步骤二：实例化具备选项机制的网络模型
print(f"[{experiment_name:^30}] 初始化模型参数..")
model = ViTRegressionAblation(
    head_type=EXP_HEAD_TYPE,
    freeze_strategy=EXP_FREEZE_STRATEGY
)
model.to(device)
# 步骤三：配置对应实验的损失函数
criterion = get_loss_function(EXP_LOSS_TYPE)
# 配置优化器
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

print(f"开始网络训练进程 | 回归头=[{EXP_HEAD_TYPE}], 损失=[{EXP_LOSS_TYPE}], 冻结=[{EXP_FREEZE_STRATEGY}]")
best_val_loss = float("inf")

if not os.path.exists(metrics_log_path):
    with open(metrics_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "experiment", "epoch", "head_type", "loss_type", "freeze_strategy", "val_loss", "val_oob"
        ])
if not os.path.exists(summary_log_path):
    with open(summary_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "experiment", "head_type", "loss_type", "freeze_strategy", "best_val_loss", "best_val_oob"
        ])

for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    total_oob_rate = 0.0  # 累计越界率的指标
    
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device) # 调整维度以适配 squeeze() 的输出
        
        optimizer.zero_grad()
        
        # 步骤四: 执行前向传播并进行预测
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * imgs.size(0)
        # 计算并记录越界率相关数据，用于后续指标分析
        total_oob_rate += evaluate_oob_rate(outputs) * imgs.size(0)

    # 验证集评估应当在未见过的数据上进行
    model.eval()
    val_loss = 0.0
    val_oob = 0.0
    val_count = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)
            val_oob += evaluate_oob_rate(outputs) * imgs.size(0)
            val_count += imgs.size(0)
            
    avg_val_loss = val_loss / max(1, val_count)
    avg_val_oob = val_oob / max(1, val_count)
    
    print(
        f"Epoch [{epoch+1}/{epochs}] | 验证集 Loss({EXP_LOSS_TYPE}): {avg_val_loss:.5f} | "
        f"物理越界比例(OOB): {avg_val_oob:.2f}%"
    )
    
    with open(metrics_log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            experiment_name,
            epoch + 1,
            EXP_HEAD_TYPE,
            EXP_LOSS_TYPE,
            EXP_FREEZE_STRATEGY,
            f"{avg_val_loss:.6f}",
            f"{avg_val_oob:.4f}",
        ])
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_val_oob = avg_val_oob
        torch.save(model.state_dict(), save_path)
    with open(summary_log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
    writer.writerow([
        experiment_name,
        EXP_HEAD_TYPE,
        EXP_LOSS_TYPE,
        EXP_FREEZE_STRATEGY,
        f"{best_val_loss:.6f}",
        f"{best_val_oob:.4f}",
    ])

print(f"\n当前参数配置运行完毕。已写入消融日志: {metrics_log_path}")
