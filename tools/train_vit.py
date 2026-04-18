"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): train_vit.py
描述 (Description): ViT 模型训练脚本（针对裁剪后的闸瓦 ROI 数据）。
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
【Step 3: 寿命预测模型训练脚本 (ViT)】
功能：
    读取经过裁剪的闸瓦图像和标签，训练改进型的 ViT 模型，使其能够根据图像纹理特征预测剩余寿命。

数据流 (Data Flow)：
    Input: 
        1. 图片目录: `vit_data/images/` (由 Step 2 生成)
        2. 标签索引: `vit_data/labels.csv`
    Process: 
        加载 BrakeShoeLifeModel -> 应用 SmoothL1Loss 损失函数 -> 迭代优化参数。
    Output: 
        训练好的寿命预测模型权重 -> 保存为 `vit_data/vit_best.pth`。
"""
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# 【加载基于 ViT_b_16 定制的物理约束回归预测模型】

from model_vit import BrakeShoeLifeModel
from path_config import VIT_IMAGES_DIR, VIT_LABELS_CSV, VIT_ROI_BEST_PTH, LOGS_DIR

# ============ 参数设置 ============
# data_dir = r"./data"
data_dir = str(VIT_IMAGES_DIR)
# csv_path = r"./data"
csv_path = str(VIT_LABELS_CSV)
# save_path = r"./data"
save_path = str(VIT_ROI_BEST_PTH)

# 默认优先利用 CUDA 算力环境进行推理/训练加速

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



batch_size = 16 # 为了保证 Transformer 自注意力梯度的全局性适当放大

epochs = 30     # 配合 Encoder 大比例冻结，增加 Epoch 数获得细微收敛

lr = 1e-4

log_path = os.path.join(str(LOGS_DIR), "train_vit_metrics.csv")
os.makedirs(str(LOGS_DIR), exist_ok=True)



# ============ Step 1: 专用 Dataset 封装处理器 ============

class BrakeShoeDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data = []

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:

                # 【数据清洗屏障保护】：过滤尚未经维保台账或人工标注修复的失效缺失标签 (-1.0)

                if float(row["remain_ratio"]) != -1.0:
                    self.data.append(row)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        img_path = os.path.join(self.img_dir, row["filename"])
        image = Image.open(img_path).convert("RGB")
        label = float(row["remain_ratio"])  # 0~1

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

# ============ Step 2: 工业级数据预处理 ============
# 训练集：加入强力数据增强（对应中期报告承诺）
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3), # 模拟光照变化
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    # 随机遮挡，增强鲁棒性
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), value=0) 
])

# 验证集：只做 Resize 和标准归一化，不做数据增强
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 划分时先使用 val_transform 保证原始数据结构
dataset_base = BrakeShoeDataset(csv_path, data_dir, transform=val_transform)
train_idx, val_idx = train_test_split(range(len(dataset_base)), test_size=0.2, random_state=42)

# 为训练集单独应用 train_transform
train_set = BrakeShoeDataset(csv_path, data_dir, transform=train_transform)
train_set.data = [dataset_base.data[i] for i in train_idx]

val_set = torch.utils.data.Subset(dataset_base, val_idx)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

# ============ Step 3: 模型 ============
# 使用我们加固过的模型，初始阶段冻结骨干网络
model = BrakeShoeLifeModel(freeze_encoder=True)
model.to(device)

# 匹配中期报告，使用 MAE 损失

criterion = nn.SmoothL1Loss() # 引入 Huber Loss (Smooth L1)，有效削弱极端噪声标签带来的梯度爆炸

optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# ============ Step 4: 训练循环 ============
best_val_loss = float("inf")

print(f"使用设备: {device}, 训练样本数: {len(train_set)}, 验证样本数: {len(val_set)}")

if not os.path.exists(log_path):
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

for epoch in range(epochs):
    # --- 训练策略：在第 10 个 Epoch 解冻骨干网络进行全局微调 ---
    if epoch == 10:
        print(">>> 第10个Epoch：解冻骨干网络，降低学习率进行微调 <<<")
        for param in model.vit.parameters():
            param.requires_grad = True
        # 调低学习率，防止破坏预训练权重
        for g in optimizer.param_groups:
            g['lr'] = lr * 0.1

    model.train()
    total_train_loss = 0.0

    for imgs, labels in train_loader:
        # unsqueeze(1) 解决维度对齐问题
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * imgs.size(0)

    # 验证
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_val_loss += loss.item() * imgs.size(0)

    avg_train_loss = total_train_loss / len(train_set)
    avg_val_loss = total_val_loss / len(val_set)

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([epoch + 1, f"{avg_train_loss:.6f}", f"{avg_val_loss:.6f}", optimizer.param_groups[0]["lr"]])

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss(MAE): {avg_train_loss:.5f} | Val Loss(MAE): {avg_val_loss:.5f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), save_path)
        print(f" => Saved best model to {save_path}")

print("\n🎉 训练完成，最佳模型已保存至：", save_path)