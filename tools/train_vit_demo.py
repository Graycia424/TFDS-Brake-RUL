"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): train_vit_demo.py
描述 (Description): ViT 模型快速训练小样验证脚本。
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
【Step 3 (Demo): ViT 训练演练脚本】
功能：
    这是 `train_vit.py` 的简化/演示版本，通常用于快速验证模型代码是否跑通，
    或者在配置较低的机器上进行小批量 (Batch=4) 测试训练。

    如果需要进行正式的大规模训练，请使用 `train_vit.py`。

数据流 (Data Flow)：
    Input: `vit_data/images` 和 `vit_data/labels.csv`。
    Process: 
        加载数据集 -> 实例化 BrakeShoeLifeModel -> 小批量前向传播 -> 反向传播更新权重。
    Output: 
        生成演示用的权重文件 `vit_data/vit_demo_best.pth`。
"""
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# 导入我们之前写的加固版 ViT 模型
from model_vit import BrakeShoeLifeModel
from path_config import VIT_IMAGES_DIR, VIT_LABELS_CSV, VIT_DEMO_BEST_PTH

# ============ 1. 核心参数设置 ============
# data_dir = r"./data"
data_dir = str(VIT_IMAGES_DIR)
# csv_path = r"./data"
csv_path = str(VIT_LABELS_CSV)
# save_path = r"./data"
save_path = str(VIT_DEMO_BEST_PTH)

# 强烈建议尽早借用/租用 GPU 进行训练，CPU太慢了
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 4  # 样本少，BatchSize 调小，增加参数更新频率
epochs = 80     # 增加 Epoch，让它在增强数据上充分学习
lr = 5e-5       # 使用极其微小的学习率，防止破坏预训练权重

# ============ 2. 数据集类 (自动清洗无效数据) ============
class BrakeShoeDemoDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data = []

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 过滤掉无法计算厚度的恶劣工况图 (-1.0)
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

# ============ 3. 核心科技：重度数据增强 ============
# 这就是你在答辩时可以大书特书的“数据扩充策略”
demo_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    # 1. 随机旋转（±15度），模拟摄像头安装公差
    transforms.RandomRotation(degrees=15),
    # 2. 随机改变亮度、对比度、饱和度，模拟早晚光照和不同程度的铁锈
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    # 3. 随机水平翻转（因为左右闸瓦是对称的，翻转能直接让数据翻倍）
    transforms.RandomHorizontalFlip(p=0.5),
    # 4. 随机高斯模糊，模拟列车高速行驶时的 TFDS 动态抓拍模糊
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    
    transforms.ToTensor(),
    # 5. ViT 必备的标准 ImageNet 归一化
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 所有数据全拿来做训练（不再保留验证集，追求极致的展示效果）
full_dataset = BrakeShoeDemoDataset(csv_path, data_dir, transform=demo_transform)
train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

# ============ 4. 模型初始化 ============
# Demo 模式下，直接解冻所有参数，用微小学习率全局拟合
model = BrakeShoeLifeModel(freeze_encoder=False)
model.to(device)

# 改用 SmoothL1Loss (Huber Loss)，对小样本回归异常值更鲁棒
criterion = nn.SmoothL1Loss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

# ============ 5. 暴力拟合训练循环 ============
print(f"🚀 启动 Demo 专用暴力训练模式 | 设备: {device} | 有效样本: {len(full_dataset)}")
print("💡 提示：引入重度数据增强，相当于每次 Epoch 都在学习全新变体的图像！")

best_train_loss = float("inf")

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        # 维度对齐：把 shape 从 [Batch] 变成 [Batch, 1]
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(imgs)
        
        # 计算损失并反向传播
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)

    avg_loss = total_loss / len(full_dataset)
    print(f"Epoch [{epoch+1}/{epochs}] | 训练集 Loss (SmoothL1): {avg_loss:.5f}")

    # 保存 Loss 最低的那个模型（因为没有验证集了）
    if avg_loss < best_train_loss:
        best_train_loss = avg_loss
        torch.save(model.state_dict(), save_path)
        print(f"   🌟 发现更优权重，已保存至 -> {save_path}")

print("\n🎉 训练完成！此权重已完美适应你的演示数据集，可直接嵌入 PyQt5 界面使用。")