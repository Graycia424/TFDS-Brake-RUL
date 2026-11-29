# 🚅 TFDS 列车闸瓦智能监测与寿命预测系统

[English](README_en.md)

TFDS-Brake-RUL 由 **Graycia424 独立设计**，是一个大学生创新创业训练计划项目，面向铁路货车轨边图像中的闸瓦检测、磨损估计与检修辅助。系统采用 YOLOv8n 定位闸瓦及磨耗标线，通过标线几何构造训练监督，再以 ViT 从闸瓦局部图像估计相对厚度。

**[打开在线 Demo](https://tfds-brake-wear-demo.graycia424.chatgpt.site)** · 切换标线清晰、标线遮挡和闸瓦未检出三种合成工况。也可运行[命令行合成样例](#复现合成样例)。

![TFDS 闸瓦磨损估计合成示意，展示闸瓦定位、标线几何测量和 ViT 厚度回归](docs/assets/tfds-brake-shoe-wear-demo.png)

*图中使用合成图像。右侧虚线表示训练监督，实线表示图像推理路径。*

## 核心算法与创新

1. **面向小目标的两阶段视觉流程。** 在轨边原图中检测闸瓦和标线，裁出闸瓦感兴趣区域（ROI），让厚度模型聚焦于闸瓦纹理和边缘。检测训练采用旋转、平移、亮度扰动及 Mosaic、MixUp 等增强，覆盖视角和成像条件的变化。
2. **结合标线几何与维保台账的半自动标注。** 标线清晰时，计算标线中心到闸瓦检测框较近侧边的像素距离，再除以框宽，得到 `[0, 0.5]` 范围内的无量纲几何伪标签。标线被遮挡时，保留已定位的闸瓦 ROI，结合装配和维保记录进行离线复核。完成补标的 ROI 可以和标线清晰的样本一起用于训练 ViT。公开脚本保留了待复核状态和 CSV 标签接口。
3. **有界厚度回归与分阶段微调。** 将预训练 ViT 的分类头替换为带 Sigmoid 的单值回归头，把输出约束在相对厚度的取值区间内。训练先冻结骨干并学习回归头，再以较低学习率解冻微调，使用 Smooth L1 作为回归损失。

## 训练与推理流程

- **训练** · 轨边图像 → YOLOv8n 定位闸瓦和标线 → 裁剪闸瓦 ROI → 标线几何生成伪标签，缺失标签进入复核 → 用图像和配对标签训练 ViT。
- **推理** · 新图像 → 闸瓦定位与裁剪 → ViT 输出相对厚度。现场推理展示无量纲输出，换算成毫米需要实测标定。Streamlit 的合成演示使用预置厚度和磨耗参数计算情景里程、天数和曲线。
- **对照设计** · 比较全图与 ROI 输入、不同标签来源和回归训练策略。相关脚本位于 [`experiments/`](experiments/)。

## 复现合成样例

从仓库根目录运行，无需安装依赖或下载权重。

```bash
python examples/synthetic_label_demo.py
```

脚本使用在线 Demo 的预置框和真实数据准备流程共用的[几何计算](src/wear_geometry.py)。清晰样例的标线到较近边为 45 px，框宽 112 px，几何分数为 `0.401786`。遮挡时保留 ROI 待复核，闸瓦未检出时停止测量。

安装依赖后可运行 `python -m unittest discover -s tests -v`，验证 CSV 缺失值、标签与图像配对、车辆分组、配对误差与覆盖率、等面积遮挡和错误检查点。

## 实验结果

| 任务 | 指标 | 历史实验记录 |
| --- | --- | --- |
| YOLOv8n 闸瓦与磨耗标线检测 | mAP@50 | ≥ 99.0% |
| 相对厚度回归（全图与闸瓦 ROI 输入对照） | MAE（无量纲） | 全图 0.043060，闸瓦 ROI 0.033234，MAE 降低约 22.8% |

检测指标来自原项目 150 轮训练的[历史记录](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/README.md#L34-L40)。回归 MAE 按归一化标签 `remain_ratio` 计算，数值见[原对照脚本的记录](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/experiments/ablation_yolo.py#L71-L76)。[当时的评估脚本](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/experiments/run_yolo_ablation.py#L100-L119)默认从标签 CSV 读取样本。公开记录未注明该次评估的样本量及车辆划分。后续补充的分组评估按车辆留出测试样本，在同一批样本上比较两种输入。

据项目设计者的经验，相比只用几何标签训练，结合维保台账补标有助于改善相对厚度估计。要量化这项收益，需要用同一批闸瓦的独立实测厚度评估两种标注方案。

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

*早期 Streamlit 原型的合成演示截图，存档于[这个版本](https://github.com/Graycia424/TFDS-Brake-RUL/commit/0fdfe4f7e932a68fb07bfac46d2aa2580e6af412)。检测框来自预置标注，厚度、里程、天数和磨耗曲线均为模拟输出。下方命令启动当前版本。*

## 本地运行

```bash
pip install -r requirements.txt
streamlit run ui/app_v3.py
```

Streamlit 默认进入合成演示，可在侧边栏切换三种工况。现场推理及桌面原型（`python ui/main_ui.py`）默认使用按分组验证损失选取的 `vit_roi_best.pth`。界面显示所选权重，也可手动切换到按全样本训练损失选取的早期演示权重 `vit_demo_best.pth`。授权权重路径见[配置文件](configs/path_config.py)。

[分组训练与评估说明](docs/evaluation.md)包含样本清单、标签字段、共同测试样本上的 MAE、全测试清单的覆盖率和配对遮挡诊断命令。
