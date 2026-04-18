"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): generate_full_labels.py
描述 (Description): 全图标签映射与转换脚本，适用于全视野 ViT 模型。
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
【数据映射子程序：全视野图像标签转换】
功能 (Function)：
    将以 ROI (区域裁剪图) 为基准生成的生存周期标签，后向映射回原始高清全图。
    主要用于实验组：直接使用完整图像进行 ViT 训练（验证 YOLO + ROI 双阶段管线的必要性与优越性）。
输入 (Input):
    vit_data/labels.csv (带有 _roi.jpg 后缀的文件列表及寿命比例标签)
输出 (Output):
    vit_data/full_labels.csv (剥离 _roi 后缀，映射到原始高分辨率全图的标签表)
"""

import csv
from pathlib import Path
from path_config import TRAIN_IMAGES_DIR, VIT_LABELS_CSV, FULL_LABELS_CSV

def to_full_filename(roi_name: str) -> str:
    """
    将裁剪后的图像名还原为原始大图文件名。
    例如: img123_roi.jpg -> img123.jpg
    """
    stem = Path(roi_name).stem
    if stem.endswith("_roi"):
        stem = stem[:-4]
    return f"{stem}.jpg"

def main() -> None:
    """主函数执行全图标签的生成"""
    src = Path(VIT_LABELS_CSV)
    dst = Path(FULL_LABELS_CSV)
    img_dir = Path(TRAIN_IMAGES_DIR)
    
    if not src.exists():
        print(f"[错误] 找不到基于 ROI 裁剪区域的标签文件: {src}")
        return
        
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    written = 0
    missing = 0
    
    # 逐行读取数据，提取并写入全视野图像记录
    with src.open("r", encoding="utf-8") as f_in, dst.open("w", newline="", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
        writer.writeheader()
        
        for row in reader:
            total += 1
            # 转换文件后缀名
            full_name = to_full_filename(row["filename"])
            full_path = img_dir / full_name
            
            # 核对原图是否真实存在
            if not full_path.exists():
                missing += 1
                continue
                
            row["filename"] = full_name
            writer.writerow(row)
            written += 1
            
    print(f"✅ 全图标签生成成功: 写入总数 {written} / 原始列表数 {total}")
    if missing > 0:
        print(f"⚠️ 注意：由于底图缺失，跳过映射的图片有: {missing} 张")

if __name__ == "__main__":
    main()
