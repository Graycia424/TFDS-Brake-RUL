"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): train_vit_full.py
描述 (Description): ViT 模型全视野图像训练脚本（用于对比 ROI 裁剪有效性）。
"""
"""
[中文说明]
基于全局标注（Full Images）的 Vision Transformer 模型训练与收敛评估脚本。
当前脚本处理完整的原图输入并预测对应的剩余寿命比例。
[English Description]
Train ViT on full images (no ROI crop) using full_labels.csv.
Input: data/train/images, data/vit_data/full_labels.csv
Output: weights/vit_full_best.pth
"""
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))
from model_vit import BrakeShoeLifeModel
from path_config import TRAIN_IMAGES_DIR, FULL_LABELS_CSV, VIT_FULL_BEST_PTH, LOGS_DIR
# ============ 参数设置 ============
data_dir = str(TRAIN_IMAGES_DIR)
csv_path = str(FULL_LABELS_CSV)
save_path = str(VIT_FULL_BEST_PTH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 16
epochs = 30
lr = 1e-4

# 日志输出配置
log_path = os.path.join(str(LOGS_DIR), "train_vit_full_metrics.csv")
os.makedirs(str(LOGS_DIR), exist_ok=True)
os.makedirs(os.path.dirname(save_path), exist_ok=True)

class BrakeShoeDataset(Dataset):
    """
    全图视角的基准数据集封装，读取未经裁剪操作的高分辨率照片
    """
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data = []
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 屏蔽缺失手工计算比例的极难样本 (-1.0) 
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

# 标准数据增强处理管线 
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), value=0),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
dataset_base = BrakeShoeDataset(csv_path, data_dir, transform=val_transform)
train_idx, val_idx = train_test_split(range(len(dataset_base)), test_size=0.2, random_state=42)
train_set = BrakeShoeDataset(csv_path, data_dir, transform=train_transform)
train_set.data = [dataset_base.data[i] for i in train_idx]
val_set = torch.utils.data.Subset(dataset_base, val_idx)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
model = BrakeShoeLifeModel(freeze_encoder=True)
model.to(device)
criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
best_val_loss = float("inf")
print(f"Device: {device}, train: {len(train_set)}, val: {len(val_set)}")
if not os.path.exists(log_path):
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr"])
for epoch in range(epochs):
    if epoch == 10:
        print(">>> Epoch 10: unfreeze backbone and reduce LR <<<")
        for param in model.vit.parameters():
            param.requires_grad = True
        for g in optimizer.param_groups:
            g["lr"] = lr * 0.1
    model.train()
    total_train_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item() * imgs.size(0)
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
    print(
        f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.5f} | "
        f"Val Loss: {avg_val_loss:.5f}"
    )
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), save_path)
        print(f" => Saved best model to {save_path}")
print("\nTraining complete. Best model saved to:", save_path)
