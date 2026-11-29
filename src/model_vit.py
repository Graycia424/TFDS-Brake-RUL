"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): model_vit.py
描述 (Description): 定制化 ViT 回归模型网络架构定义，包含 Freeze Encoder 与 Sigmoid Head。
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
【Model Definition: 改进型视觉 Transformer (ViT) 定义】
功能：
    定义用于剩余寿命预测的深度学习网络结构。
    基于 PyTorch 的 torchvision.models.vit_b_16 进行修改，使其适用于回归任务。

核心改进 (Key Improvements)：
    1. Freeze Encoder: 冻结了 ViT 的大部分特征提取层参数，防止在小样本数据上过拟合。
    2. Sigmoid Head: 将原本用于分类的输出层替换为 `Linear -> Sigmoid` 结构。
       - 原因：磨损比例（寿命）是 0 到 1 之间的连续值，Sigmoid 函数能完美将其约束在物理合理的区间内，
         避免了 ReLU 可能产生的无界输出。

被调用方 (Used By):
    - train_vit.py (用于训练)
    - main_ui.py / app_v2.py (用于推理预测)
"""
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class BrakeShoeLifeModel(nn.Module):
    def __init__(self, freeze_encoder=True, pretrained=True):
        super().__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        
        if freeze_encoder:
            for param in self.vit.parameters():
                param.requires_grad = False
                
        in_features = self.vit.heads.head.in_features
        

        # 【核心改进：定制化回归头】

        self.vit.heads = nn.Sequential(
            nn.Dropout(p=0.3),                 
            nn.Linear(in_features, 1),         

            nn.Sigmoid()  # 使用 Sigmoid 激活函数，将输出严格约束在 [0, 1] 区间，契合磨损比例的物理意义

        )
        
        for param in self.vit.heads.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.vit(x)

# 测试代码逻辑是否通顺
if __name__ == "__main__":
    import torch
    model = BrakeShoeLifeModel(freeze_encoder=True)
    dummy_input = torch.randn(2, 3, 224, 224) # 模拟两张 224x224 的图片
    output = model(dummy_input)
    print(f"模型输出 shape: {output.shape}") 
    print(f"模型输出样例: \n{output}")