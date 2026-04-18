"""
项目名称 (Project): TFDS 列车闸瓦智能监测与寿命预测系统 (Railway Brake Shoe Intelligent Monitoring & RUL Prediction System)
模块 (Module): train.py
描述 (Description): YOLO 空间感知检测模型主训练启动项。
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
【Step 1: 目标检测模型训练脚本 (YOLOv8)】
功能：
    该脚本负责训练 YOLOv8 目标检测模型，用于在复杂的轨边图像中精确定位“闸瓦(brake_shoe)”和“标线(markline)”。
    这是整个系统的第一步，只有先定位到目标，才能进行后续的寿命分析。

数据流 (Data Flow)：
    Input: 读取 `data.yaml` 配置文件，加载 `train/` 和 `valid/` 目录下的原始图像及 YOLO 格式标签。
    Process: 使用 yolov8n.pt 预训练权重进行迁移学习，应用马赛克增强(Mosaic)和混合增强(Mixup)以适应恶劣工况。
    Output: 训练完成后，在 `runs/detect/train/weights/` 目录下生成 `best.pt` 权重文件。
"""
from ultralytics import YOLO
import os
from path_config import DATA_YAML
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

def train_robust_yolo():
    # 建议使用 nano 版本 (yolov8n.pt)，在小样本下参数量小，反而不容易严重过拟合，且推理极快
    model = YOLO("yolov8n.pt")  

    print("🚀 启动小样本专用 YOLO 强化训练模式...")
    
    # 开始训练：注入大量的数据增强参数
    model.train(
        # 🚨注意：这里一定要改成你从Roboflow下载并解压后的 data.yaml 的绝对路径！
        # data=r"./data",
        data=str(DATA_YAML),
        epochs=150,                   # 样本少，必须增加训练轮数让增强数据充分发挥作用
        imgsz=640,                    
        batch=8,                      # 批次大小调小，引入更多梯度波动，有助于跳出局部最优
        workers=2,
        
        # ============ 核心科技：针对少样本的重度数据增强 ============
        mosaic=1.0,                   # 100% 开启马赛克增强 (将4张图拼成1张，极大丰富背景复杂性)
        mixup=0.2,                    # 图像混合，让模型适应极端模糊和重叠
        degrees=15.0,                 # 随机旋转 ±15度 (模拟铁轨摄像头安装的微小公差)
        translate=0.2,                # 随机平移 20% (彻底防止模型死记闸瓦一定在图片正中央)
        scale=0.5,                    # 随机缩放 50% (模拟列车距离镜头的远近变化)
        
        # ============ 光照与颜色扰动 (应对生锈、油污、早晚光差) ============
        hsv_h=0.015,                  # 色调随机扰动
        hsv_s=0.7,                    # 饱和度扰动 (模拟生锈颜色的深浅不一)
        hsv_v=0.4,                    # 亮度扰动 (模拟晴天、阴天、夜间不同的打光环境)
        fliplr=0.5,                   # 50% 概率左右翻转 (因为闸瓦是左右对称的，直接让有效数据翻倍)
        
        # ============ 正则化防过拟合 ============
        dropout=0.1,                  # 随机丢弃部分神经元，打破死记硬背
        patience=50                   # 如果 50 轮模型性能都没有提升，则提前停止
    )

if __name__ == '__main__':
    train_robust_yolo()