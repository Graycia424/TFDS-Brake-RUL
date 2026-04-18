"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): picture.py
描述 (Description): 图像处理辅助工具，包含基本的图片存取、标注绘制。
"""

import sys
from pathlib import Path

__current_dir = Path(__file__).resolve().parent
__root_dir = __current_dir.parent
if str(__root_dir) not in sys.path:
    sys.path.append(str(__root_dir))
    sys.path.append(str(__root_dir / "src"))
    sys.path.append(str(__root_dir / "configs"))

import os
import cv2
import numpy as np
import random
import argparse
# -----------------------------
# 基础增强 (对应 train.py 配置)
# -----------------------------

def random_rotation(img, degrees=45):
    h, w = img.shape[:2]
    # 固定旋转角度方便展示
    angle = degrees 
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))

def random_translation(img, translate=0.3):
    h, w = img.shape[:2]
    # 固定平移方便展示
    tx = int(translate * w)
    ty = int(translate * h)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))

def random_scale(img, scale_range=0.5):
    h, w = img.shape[:2]
    # 固定缩小一倍方便展示
    s = 0.5 
    new_w, new_h = int(w * s), int(h * s)
    resized = cv2.resize(img, (new_w, new_h))
    
    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    if s < 1.0:
        y_off = (h - new_h) // 2
        x_off = (w - new_w) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    else:
        y_off = (new_h - h) // 2
        x_off = (new_w - w) // 2
        canvas = resized[y_off:y_off+h, x_off:x_off+w]
    return canvas

def color_jitter(img, h_gain=0.2, s_gain=0.8, v_gain=0.5):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    # 固定颜色偏移，让效果非常明显
    h_r = h_gain * 180
    s_r = s_gain
    v_r = v_gain
    
    hsv[:, :, 0] = (hsv[:, :, 0] + h_r) % 180
    hsv[:, :, 1] *= (1 + s_r)
    hsv[:, :, 2] *= (1 - v_r) # 降低亮度
    
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def horizontal_flip(img):
    return cv2.flip(img, 1)
# -----------------------------
# Mosaic 4图拼接 (mosaic=1.0)
# -----------------------------

def mosaic_4(imgs, size=640):
    assert len(imgs) >= 4, "Mosaic需要至少4张图"
    s = size
    mosaic_img = np.full((s, s, 3), 114, dtype=np.uint8)
    
    # 随机生成拼接中心点 (更真实的 YOLO Mosaic)
    xc = int(random.uniform(s * 0.3, s * 0.7))
    yc = int(random.uniform(s * 0.3, s * 0.7))
    
    for i, img in enumerate(imgs[:4]):
        # 将图片等比缩放到接近尺寸
        h0, w0 = img.shape[:2]
        r = s / max(h0, w0)
        new_w, new_h = int(w0 * r), int(h0 * r)
        img = cv2.resize(img, (new_w, new_h))
        h, w = img.shape[:2]
        
        # 计算在 mosaic 图中的坐标: x1a, y1a, x2a, y2a
        # 计算从原图中截取的坐标: x1b, y1b, x2b, y2b
        if i == 0:  # top-left
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:  # top-right
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, s - xc), h
        elif i == 2:  # bottom-left
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        elif i == 3:  # bottom-right
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s), min(s, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, s - xc), min(y2a - y1a, h)
        # 贴图
        mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        
    return mosaic_img
# -----------------------------
# MixUp 两图融合 (mixup=0.2)
# -----------------------------

def mixup(img1, img2, alpha=0.5):
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)
# -----------------------------
# 拼接展示图（PPT用多行网格排版）
# -----------------------------

def create_demo_grid(images, labels, cols=4, size=350):
    resized = [cv2.resize(img, (size, size)) for img in images]
    
    # 补齐空格
    while len(resized) % cols != 0:
        resized.append(np.full((size, size, 3), 255, dtype=np.uint8))
        labels.append("")
        
    rows = []
    for i in range(0, len(resized), cols):
        row_imgs = resized[i:i+cols]
        row_labels = labels[i:i+cols]
        grid_row = np.hstack(row_imgs)
        
        for j, label in enumerate(row_labels):
            if label:
                # 为了在各种背景下均可见，绘制带黑边的白字
                text_x = j * size + 10
                text_y = 35
                cv2.putText(grid_row, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(grid_row, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        rows.append(grid_row)
        
    return np.vstack(rows)
# -----------------------------
# 主流程
# -----------------------------

def main(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    img_paths = [r"./data"]
    assert len(img_paths) >= 1, "至少需要1张图"
    imgs = [cv2.imread(p) for p in img_paths]
    
    base_img = imgs[0]
    if base_img is None:
        print("图片路径可能错误，无法读取 1.jpg")
        return
    # 对应 train.py 里的各项增强 (强显化参数)
    rot = random_rotation(base_img, 45)                       # 旋转加剧到45度
    trans = random_translation(base_img, 0.3)                 # 平移加剧到30%
    scale = random_scale(base_img, 0.5)                       # 强制缩小到50%展示边缘
    hsv = color_jitter(base_img, 0.2, 0.8, 0.5)               # 强行染成另一种冷色调
    flip = horizontal_flip(base_img)                          # 保持翻转
    # 拼接类增强
    mosaic_imgs = imgs.copy()
    # 为了PPT展示能够一眼看懂Mosaic是在干嘛，使用四张特效截然不同而且尺寸不一的图硬拼
    mosaic_imgs.extend([rot, hsv, scale])
    mos = mosaic_4(mosaic_imgs[:4])                           
    
    # Mixup: 用原图强制叠加水平翻转的图，出现明显的重影视角，观众一眼就懂
    mix = mixup(base_img, flip, 0.5)                   
    # 保存单图
    cv2.imwrite(os.path.join(output_dir, "0_original.jpg"), base_img)
    cv2.imwrite(os.path.join(output_dir, "1_rotation.jpg"), rot)
    cv2.imwrite(os.path.join(output_dir, "2_translation.jpg"), trans)
    cv2.imwrite(os.path.join(output_dir, "3_scale.jpg"), scale)
    cv2.imwrite(os.path.join(output_dir, "4_color_jitter.jpg"), hsv)
    cv2.imwrite(os.path.join(output_dir, "5_flip.jpg"), flip)
    cv2.imwrite(os.path.join(output_dir, "6_mosaic.jpg"), mos)
    cv2.imwrite(os.path.join(output_dir, "7_mixup.jpg"), mix)
    # 拼接展示图 (排版为2行4列)，更适合PPT横版使用
    demo_images = [base_img, rot, trans, scale, hsv, flip, mos, mix]
    demo_labels = ["Original", "Rotation (45 deg)", "Translation (30%)", "Scale (50%)", 
                   "Color Jitter (Strong)", "Horiz Flip", "Mosaic", "MixUp"]
    demo = create_demo_grid(demo_images, demo_labels, cols=4, size=350)
    cv2.imwrite(os.path.join(output_dir, "demo_all_ppt.jpg"), demo)
    print(f"✅ 生成完毕! 所有结果与PPT展示图已输出在: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default=".")
    parser.add_argument("--output_dir", type=str, default="./output")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)