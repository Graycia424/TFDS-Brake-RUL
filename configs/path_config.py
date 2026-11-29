"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): path_config.py
描述 (Description): 全局路径配置文件，集中管理跨模块调用的绝对与相对路径。
"""
from pathlib import Path
import re

# 项目根目录，基于单前文件的相对位置计算 (Root directory of the project)
ROOT_DIR = Path(__file__).resolve().parent.parent

# YOLO v8 训练数据配置文件 (YOLO v8 Training Configuration)
DATA_YAML = ROOT_DIR / "configs" / "data.yaml"

# 原始训练图像目录，用于提取 ROI (Original training images directory, used for ROI cropping)
TRAIN_IMAGES_DIR = ROOT_DIR / "data" / "train" / "images"

# ViT (Vision Transformer) 训练数据图像目录 (ViT training data directory)
VIT_IMAGES_DIR = ROOT_DIR / "data" / "vit_data" / "images"

# ViT 训练标签文件路径 (ViT training labels)
VIT_LABELS_CSV = ROOT_DIR / "data" / "vit_data" / "labels.csv"

# 训练和消融实验日志目录 (Training and ablation experiment logs directory)
LOGS_DIR = ROOT_DIR / "logs"

# 全图标签映射文件 (Full image labels mapping)
FULL_LABELS_CSV = ROOT_DIR / "data" / "vit_data" / "full_labels.csv"

# 权重和模型文件路径配置 (Weights and Models)
VIT_BEST_PTH = ROOT_DIR / "weights" / "vit_best.pth"
VIT_ROI_BEST_PTH = ROOT_DIR / "weights" / "vit_roi_best.pth"
VIT_FULL_BEST_PTH = ROOT_DIR / "weights" / "vit_full_best.pth"
VIT_DEMO_BEST_PTH = ROOT_DIR / "weights" / "vit_demo_best.pth"

UI_VIT_CHECKPOINTS = {
    "ROI 回归（按分组验证损失选优）": VIT_ROI_BEST_PTH,
    "旧版演示（按全样本训练损失选优）": VIT_DEMO_BEST_PTH,
}

def get_latest_yolo_best() -> Path:
    """
    获取最新训练出的 YOLO best.pt 权重文件路径。
    自动扫描 runs/detect 目录下的 train 文件夹，找到最新生成的权重。
    """
    # 默认的 YOLO v8 训练输出目录
    detect_dir = ROOT_DIR / "runs" / "detect"

    if not detect_dir.exists():
        return detect_dir / "train" / "weights" / "best.pt"

    run_dirs = []
    # 遍历所有运行记录结果，寻找最大序号的 train 文件夹
    for p in detect_dir.iterdir():
        if not p.is_dir():
            continue

        if p.name == "train":
            rank = 1
        else:
            m = re.fullmatch(r"train(\d+)", p.name)
            if not m:
                continue
            rank = int(m.group(1))

        run_dirs.append((rank, p.stat().st_mtime, p))

    if not run_dirs:
        return detect_dir / "train" / "weights" / "best.pt"

    # 按序号排序获取最新的目录
    _, _, latest_dir = sorted(run_dirs, key=lambda x: (x[0], x[1]))[-1]
    return latest_dir / "weights" / "best.pt"
