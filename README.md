# 🚅 TFDS 列车闸瓦智能监测与寿命预测系统

[English](README_en.md)

本项目为大学生创新创业训练计划项目，面向铁路货车轨边图像中的闸瓦检测、磨损估计与检修辅助。系统采用 YOLOv8n 定位闸瓦及磨耗标线，通过标线几何构造训练监督，再以 ViT 从闸瓦局部图像估计相对厚度。

**[打开在线 Demo](https://tfds-brake-wear-demo.graycia424.chatgpt.site)** · 切换标线清晰、标线遮挡和闸瓦未检出三种合成工况。

![TFDS 闸瓦磨损估计合成示意，展示闸瓦定位、标线几何测量和 ViT 厚度回归](docs/assets/tfds-brake-shoe-wear-demo.png)

*图中使用合成图像。右侧虚线表示训练监督，实线表示图像推理路径。*

## 核心算法与创新

1. **面向小目标的两阶段视觉流程。** 在轨边原图中检测闸瓦和标线，裁出闸瓦感兴趣区域（ROI），让厚度模型聚焦于闸瓦纹理和边缘。检测训练采用旋转、平移、亮度扰动及 Mosaic、MixUp 等增强，覆盖视角和成像条件的变化。
2. **基于磨耗标线的半自动标注。** 在可检测到标线的样本中，计算标线中心到闸瓦边缘的像素距离，并按闸瓦检测框宽度归一化，生成相对厚度伪标签。未检出标线时仍保留已定位的闸瓦 ROI，并将样本标记为待复核。项目在离线数据准备中结合装配和维保台账辅助复核与补标，公开脚本保留了待复核状态和 CSV 标签接口。
3. **有界厚度回归与分阶段微调。** 将预训练 ViT 的分类头替换为带 Sigmoid 的单值回归头，把输出约束在相对厚度的取值区间内。训练先冻结骨干并学习回归头，再以较低学习率解冻微调，使用 Smooth L1 作为回归损失。

## 训练与推理流程

- **训练** · 轨边图像 → YOLOv8n 定位闸瓦和标线 → 裁剪闸瓦 ROI → 标线几何生成伪标签，缺失标签进入复核 → 用图像和配对标签训练 ViT。
- **推理** · 新图像 → 闸瓦定位与裁剪 → ViT 输出相对厚度。Web 端基于设定的标称厚度、检修阈值、磨耗率和日均里程，换算当前厚度并估算剩余里程及天数。
- **对照设计** · 比较全图与 ROI 输入、不同标签来源和回归训练策略。相关脚本位于 [`experiments/`](experiments/)。

## 实验结果

| 任务 | 指标 | 项目实验结果 |
| --- | --- | --- |
| YOLOv8n 闸瓦与磨耗标线检测 | mAP@50 | ≥ 99.0% |
| 相对厚度回归 | MAE（无量纲） | 全图 0.043060，闸瓦 ROI 0.033234，MAE 降低约 22.8% |

真实 TFDS 图像及标注、车辆维保台账和业务模型权重仅供项目内部使用。在线 Demo 与界面截图使用合成样例。

## 代码导览

| 模块 | 作用 |
| --- | --- |
| [`configs/`](configs/) | 数据、权重及训练路径配置 |
| [`tools/train.py`](tools/train.py) | YOLOv8n 检测训练与增强 |
| [`src/prepare_vit_dataset.py`](src/prepare_vit_dataset.py) | 闸瓦裁剪、几何伪标签与待复核样本导出 |
| [`src/model_vit.py`](src/model_vit.py) · [`tools/train_vit.py`](tools/train_vit.py) | ViT 回归头与分阶段训练 |
| [`experiments/`](experiments/) | ROI、数据来源及模型策略的对照实验脚本 |
| [`ui/`](ui/) | PyQt5 桌面原型和 Streamlit Web 原型 |

## Streamlit 界面预览

![原版 Streamlit 界面的合成样例运行截图](docs/assets/tfds-streamlit-synthetic-preview.jpg)

*原版 Streamlit 界面的本地运行截图。检测框来自预置标注，图中的厚度、里程、天数和退化曲线均为模拟输出。*

## 本地查看

从仓库根目录安装依赖。完整推理需要另行通过授权渠道准备模型权重，权重路径见 [`configs/path_config.py`](configs/path_config.py)。

```bash
pip install -r requirements.txt
python ui/main_ui.py
```

启动 Web 原型时，将 `src` 和 `configs` 加入 Python 模块搜索路径。

```powershell
$env:PYTHONPATH = "$($PWD.Path)/src;$($PWD.Path)/configs"
streamlit run ui/app_v3.py
```

```bash
PYTHONPATH="$PWD/src:$PWD/configs" streamlit run ui/app_v3.py
```
