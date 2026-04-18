"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): run_yolo_ablation.py
描述 (Description): YOLO 感知边界与抗干扰消融实验启动引擎。
"""
import sys
from pathlib import Path
# Add project root to sys.path
__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))
"""
【消融实验：YOLO感知与数据增强】
本脚本用于评估YOLO基础的ROI裁剪精度和不同增强策略对上游任务的支持效果。
功能：
    * 实验1：对比YOLO-ROI裁剪与全图输入对ViT模型性能的影响
    * 实验2：验证空间感知、图像混合、其他增强手段的必要性与收益
操作方式：
    修改 RUN_TASK 变量选择实验类型。
"""
import sys
import os
import csv
import torch
import cv2
import pandas as pd
from ultralytics import YOLO

# 步骤一：导入检测与裁剪流程包装组件
from ablation_yolo import get_vit_input_image, train_yolo_ablation
from model_vit import BrakeShoeLifeModel
from path_config import VIT_LABELS_CSV, VIT_ROI_BEST_PTH, VIT_FULL_BEST_PTH, LOGS_DIR

# =====================================================================
#                       【检测策略设定区】
# =====================================================================
# 指令分发标识:
# 'exp1' (执行ROI裁剪评估) | 'exp2' (执行增强策略验证)
RUN_TASK = 'exp1'
# ----------------- 实验1 (YOLO前置裁剪) 配置 -----------------
# True：使用YOLO定位裁剪输入网络 | False：全图直接输入网络
USE_ROI_CROP = True
# 已训练完成的 ViT 权重（分别对应 ROI 和 全图训练）
VIT_ROI_WEIGHTS = str(VIT_ROI_BEST_PTH)
VIT_FULL_WEIGHTS = str(VIT_FULL_BEST_PTH)
# 评估样本上限（None 表示使用全部）
EVAL_MAX_SAMPLES = None
# 评估日志
LOG_PATH = os.path.join(str(LOGS_DIR), "ablation_yolo_roi_full.csv")
os.makedirs(str(LOGS_DIR), exist_ok=True)
# ----------------- 实验2 (YOLO数据增强) 配置 -----------------
# 支持参数: 'all' (全部使用), 'no_spatial' (无空间变换), 'no_mix' (无图像混合)
YOLO_AUG_STRATEGY = 'all'
# =====================================================================

def _evaluate_vit_on_split(yolo_model, vit_weights, use_roi_crop, df, device, transform):
    if not os.path.exists(vit_weights):
        print(f"缺少权重文件: {vit_weights}，请先完成对应训练。")
        return None
    vit_model = BrakeShoeLifeModel().to(device)
    vit_model.load_state_dict(torch.load(vit_weights, map_location=device))
    vit_model.eval()
    mae_sum = 0.0
    valid_count = 0
    for _, row in df.iterrows():
        img_path = row['img_path'] if 'img_path' in df.columns else f"vit_data/images/{row['filename']}"
        label = float(row['remain_ratio'])
        if label < 0:
            continue
        roi_img_np = get_vit_input_image(
            image_path=img_path,
            yolo_model=yolo_model,
            use_roi_crop=use_roi_crop
        )
        if roi_img_np is not None:
            input_tensor = transform(roi_img_np).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = vit_model(input_tensor).item()
            mae_sum += abs(pred - label)
            valid_count += 1
    if valid_count == 0:
        return None
    return mae_sum / valid_count

def run_experiment_1_roi_vs_full():
    """ 评估有无前置位置聚焦验证对比对性能的影响 """
    print("开始执行评估流程，进行 ROI 和 全图两套权重对比。")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 加载已训练完成的模型权重
    print("正在载入参数配置...")
    try:
        yolo_model = YOLO('runs/detect/train/weights/best.pt')  # 使用最佳权重
    except:
        yolo_model = YOLO('yolov8n.pt') # 缺失则加载基础权重容错
    import torchvision.transforms as T
    transform = T.Compose([
        T.ToPILImage(), T.Resize((224, 224)), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    df = pd.read_csv(VIT_LABELS_CSV)
    if EVAL_MAX_SAMPLES is not None:
        df = df.head(EVAL_MAX_SAMPLES)
        
    roi_mae = _evaluate_vit_on_split(
        yolo_model=yolo_model,
        vit_weights=VIT_ROI_WEIGHTS,
        use_roi_crop=True,
        df=df,
        device=device,
        transform=transform,
    )
    full_mae = _evaluate_vit_on_split(
        yolo_model=yolo_model,
        vit_weights=VIT_FULL_WEIGHTS,
        use_roi_crop=False,
        df=df,
        device=device,
        transform=transform,
    )
    
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "weights", "use_roi_crop", "mae"])
            
    if roi_mae is not None:
        print(f"ROI 训练权重评估 MAE: {roi_mae:.4f} (USE_ROI_CROP=True)")
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["roi", VIT_ROI_WEIGHTS, True, f"{roi_mae:.6f}"])
            
    if full_mae is not None:
        print(f"全图训练权重评估 MAE: {full_mae:.4f} (USE_ROI_CROP=False)")
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["full", VIT_FULL_WEIGHTS, False, f"{full_mae:.6f}"])
            
    if roi_mae is not None and full_mae is not None:
        print("流程完毕，请以同一验证集 MAE 对比 ROI 和 全图权重。")

def run_experiment_2_yolo_aug():
    """ 假定分支设定激活相应环境重新训练网络以做效能比对 """
    print(f"启动实验进程，当前所选的特征增强策略: '{YOLO_AUG_STRATEGY}'")
    # 指定特定数据组合配置以启动学习计算进程
    train_yolo_ablation(experiment_type=YOLO_AUG_STRATEGY)
    print("训练子进程已部署，运行结束后请从 runs/detect 日志目录摘取 mAP@50 数据记录归档。")

if __name__ == '__main__':
    if RUN_TASK == 'exp1':
        run_experiment_1_roi_vs_full()
    elif RUN_TASK == 'exp2':
        run_experiment_2_yolo_aug()
    else:
        print("无效的执行指令标识参数，请排查脚本内的 RUN_TASK 变量配置。")
