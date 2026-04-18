"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): clear.py
描述 (Description): 系统清理工具，用于清理冗余日志和无用的缓存文件。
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
【Utility: 环境清理与重置脚本】
功能：
    这个脚本用于“一键重置”项目环境，删除所有训练产生的中间文件和结果。
    当你想要重新开始训练，或者数据出问题想要彻底清空缓存时运行此脚本。
数据流 (Data Flow)：
    Input: 定义在脚本中的 `folders_to_delete` (如 runs/, vit_data/, labels/ 等)。
    Process: 
        1. 递归删除指定的文件夹。
        2. 扫描并删除 YOLO 自动生成的缓存文件 (*.cache, *.npy)，防止加载旧数据的缓存。
    Output: 一个干净的、随时可以重新开始训练的项目目录结构。
警告：此操作不可逆，请谨慎使用！
"""
import os
import shutil
from pathlib import Path
from path_config import ROOT_DIR
# 你的项目根目录 (请根据实际情况修改)
# base_dir = Path(r"./data")
base_dir = ROOT_DIR
# 1. 需要被连根拔起的文件夹 (旧标签、旧训练权重、旧的ViT裁剪数据)
folders_to_delete = [
    base_dir / "labels",            # 删掉所有旧的 txt 标签
    base_dir / "runs",              # 删掉 YOLO 之前的所有训练权重和预测结果
    base_dir / "vit_data",          # 删掉之前 prepare_vit_dataset.py 提取的废图
]
for folder in folders_to_delete:
    if folder.exists():
        shutil.rmtree(folder)
        print(f"✅ 已彻底删除文件夹: {folder}")
# 2. 清理潜伏的 YOLO 缓存文件 (极其重要，否则 YOLO 会默认读取旧标签)
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.endswith(".cache"):
            cache_file = Path(root) / file
            cache_file.unlink()
            print(f"✅ 已清理缓存文件: {cache_file}")
print("🎉 本地环境已清理完毕，现在是一个干净的白板了！")