"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): picture.py
描述 (Description): 读取样例图像，输出几何变换、颜色扰动、Mosaic 与 MixUp 的对照图。
"""

from pathlib import Path
import cv2
import numpy as np
import random
import argparse
# -----------------------------
# 用于图像增强示意的变换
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
    s = scale_range
    new_w, new_h = max(1, int(w * s)), max(1, int(h * s))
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
        new_w, new_h = max(1, int(w0 * r)), max(1, int(h0 * r))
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
    imgs = []
    for path in sorted(Path(input_dir).iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        raw = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if image is not None:
            imgs.append(image)
        if len(imgs) == 4:
            break
    if not imgs:
        raise ValueError(f"未找到可读取的 JPG 或 PNG 图像：{input_dir}")
    base_img = imgs[0]
    # 预览使用较强的变换幅度，实际训练参数见 tools/train.py。
    rot = random_rotation(base_img, 45)                       # 旋转加剧到45度
    trans = random_translation(base_img, 0.3)                 # 平移加剧到30%
    scale = random_scale(base_img, 0.5)                       # 强制缩小到50%展示边缘
    hsv = color_jitter(base_img, 0.2, 0.8, 0.5)               # 强行染成另一种冷色调
    flip = horizontal_flip(base_img)                          # 保持翻转
    # 拼接类增强
    mosaic_imgs = imgs.copy()
    # 输入图像不足四张时，用变换后的图像补足 Mosaic 的输入。
    mosaic_imgs.extend([rot, hsv, scale])
    mos = mosaic_4(mosaic_imgs[:4])                           
    
    # MixUp 示意使用原图及其水平翻转图。
    mix = mixup(base_img, flip, 0.5)                   
    demo_images = [base_img, rot, trans, scale, hsv, flip, mos, mix]
    demo_labels = ["Original", "Rotation (45 deg)", "Translation (30%)", "Scale (50%)", 
                   "Color Jitter (Strong)", "Horiz Flip", "Mosaic", "MixUp"]
    demo = create_demo_grid(demo_images, demo_labels, cols=4, size=350)
    names = ("0_original", "1_rotation", "2_translation", "3_scale", "4_color_jitter",
             "5_flip", "6_mosaic", "7_mixup", "demo_all_ppt")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, image in zip(names, [*demo_images, demo]):
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise OSError(f"无法编码图像：{name}")
        encoded.tofile(destination / f"{name}.jpg")
    print(f"已保存 8 张增强示例和 1 张对照图：{destination}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=Path(__file__).resolve().parents[1] / "examples" / "assets")
    parser.add_argument("--output_dir", type=str, default="./output")
    args = parser.parse_args()
    try:
        main(args.input_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
