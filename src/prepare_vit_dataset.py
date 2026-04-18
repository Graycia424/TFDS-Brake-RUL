"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): prepare_vit_dataset.py
描述 (Description): 利用 YOLO 检测结果精准裁剪闸瓦 ROI 区域，结合多源台账清洗数据生成寿命标签。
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
【Step 2: ViT 数据集构建与预处理脚本】
功能：
    利用训练好的 YOLO 检测模型，从原始高分辨率图像中自动“抠图”（裁剪）出闸瓦区域 (ROI)。
    同时，根据检测到的标线位置（几何特征）计算并通过台账数据清洗，生成用于 ViT 训练的寿命标签。

数据流 (Data Flow)：
    Input: 
        1. 原始图像文件夹 (source_dir)
        2. 训练好的 YOLO 权重 (model_path, e.g., runs/.../best.pt)
    Process: 
        YOLO 推理 -> 获取物体坐标 -> 裁剪闸瓦图片 -> 几何计算/台账对齐获取寿命比例(0~1)。
    Output: 
        1. 裁剪后的纯净闸瓦图像 -> 保存至 `vit_data/images/`
        2. 对应的寿命标签文件 -> 保存至 `vit_data/labels.csv`
"""
import os
import cv2
import csv
from ultralytics import YOLO
from path_config import get_latest_yolo_best, TRAIN_IMAGES_DIR, VIT_IMAGES_DIR, VIT_LABELS_CSV

# ============ 参数设置 ============
CONF_THRES = 0.5 # 新模型变强了，把门槛调高，只要最确定的闸瓦
# 🚨换成你刚刚跑出来的最新 best.pt 路径
# model_path = r"./data"
model_path = str(get_latest_yolo_best())
# 🚨换成从 Roboflow 解压出来的新图片路径
# source_dir = r"./data"
source_dir = str(TRAIN_IMAGES_DIR)

# save_dir = r"./data"
save_dir = str(VIT_IMAGES_DIR)
# csv_path = r"./data"
csv_path = str(VIT_LABELS_CSV)

os.makedirs(save_dir, exist_ok=True)
model = YOLO(model_path)

# ============ 打开CSV文件 ============
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    # remain_ratio: 如果为 -1.0，说明是恶劣工况，需要人工/台账补齐真实寿命
    writer.writerow(["filename", "remain_ratio", "side", "status"])

    for img_name in os.listdir(source_dir):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(source_dir, img_name)
        results = model.predict(source=img_path, conf=CONF_THRES, verbose=False)

        img = cv2.imread(img_path)
        if img is None:
            print(f"[错误] 无法读取图片: {img_name}")
            continue

        brake_shoe = None
        mark1, mark2 = None, None

        # 遍历 YOLO 检测框
        for box in results[0].boxes:
            cls = int(box.cls[0])
            xyxy = box.xyxy[0].cpu().numpy().astype(int)

            if cls == 0:
                brake_shoe = xyxy
            elif cls == 1:
                mark1 = xyxy
            elif cls == 2:
                mark2 = xyxy

        # 【核心修改1】：只要找不到闸瓦，才跳过。
        if brake_shoe is None:
            print(f"[严重警告] YOLO彻底瞎了，找不到闸瓦本体，已跳过: {img_name}")
            continue

        # 【核心修改2】：无论有没有标线，都先裁剪闸瓦 ROI！
        x1, y1, x2, y2 = brake_shoe
        roi = img[y1:y2, x1:x2]
        roi_name = f"{os.path.splitext(img_name)[0]}_roi.jpg"
        cv2.imwrite(os.path.join(save_dir, roi_name), roi)

        shoe_width = x2 - x1
        remain_ratio = -1.0 # 默认异常值
        side = "unknown"
        status = "Needs_Manual_Label" # 标记为需要人工复核

        # 【核心修改3】：只有在至少检测到一条标线时，才尝试计算像素比例
        if mark1 is not None or mark2 is not None:
            centers = []
            for m in [mark1, mark2]:
                if m is not None:
                    cx = (m[0] + m[2]) / 2
                    cy = (m[1] + m[3]) / 2
                    centers.append((cx, cy))

            avg_mark_x = sum([c[0] for c in centers]) / len(centers)
            brake_center_x = (x1 + x2) / 2

            if avg_mark_x < brake_center_x:
                side = "left"
                remain_ratio = (avg_mark_x - x1) / shoe_width
            else:
                side = "right"
                remain_ratio = (x2 - avg_mark_x) / shoe_width

            remain_ratio = max(0.0, min(1.0, remain_ratio))
            status = "Auto_Calculated"

        # 写入 CSV
        writer.writerow([roi_name, round(remain_ratio, 4) if remain_ratio != -1.0 else -1.0, side, status])
        
        if status == "Auto_Calculated":
            print(f"[OK] {img_name}: 正常计算厚度 {remain_ratio:.4f} ({side})")
        else:
            print(f"[注意] {img_name}: 恶劣工况！已保留 ROI，但无标线，已打上 -1.0 标记，请查台账补齐。")

print("\n🚀 数据准备完成！恶劣工况样本已成功保留。请检查 labels.csv 中 status 为 Needs_Manual_Label 的数据。")