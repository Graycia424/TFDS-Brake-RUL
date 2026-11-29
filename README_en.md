# 🚅 TFDS Railway Brake Shoe Monitoring and RUL Estimation

[中文版](README.md)

This undergraduate innovation project studies brake shoe detection and wear estimation in trackside images of freight trains. The system uses YOLOv8n to locate brake shoes and wear marks, builds training supervision from mark geometry, and uses a Vision Transformer (ViT) to estimate relative thickness from cropped brake shoe images.

**[Open the interactive demo](https://tfds-brake-wear-demo.graycia424.chatgpt.site)** · Explore synthetic cases with a clear wear mark, an occluded mark, or a missed brake shoe detection.

![Synthetic demonstration of brake shoe detection, wear-mark measurement, and ViT thickness regression](docs/assets/tfds-brake-shoe-wear-demo.png)

*The figure uses synthetic imagery. On the right, dashed arrows indicate training supervision and solid arrows indicate the image inference path.*

## Key Algorithmic Contributions

1. **Two-stage vision pipeline for small targets.** The detector locates brake shoes and wear marks in the original trackside image. Cropping a region of interest (ROI) lets the thickness model focus on the brake shoe's texture and edges. Detector training uses rotation, translation, brightness perturbation, Mosaic, and MixUp to account for varied viewpoints and imaging conditions.
2. **Geometry-based semi-automatic labeling.** When wear marks are detected, the pixel distance from the center of the mark to the brake shoe edge is normalized by the width of the detected brake shoe box to produce a relative-thickness pseudo-label. When marks are missing, the detected brake shoe crop is retained and flagged for review. The project's offline data preparation uses installation and maintenance records to support review and annotation. The public script exposes the review status and CSV label interface.
3. **Bounded thickness regression with staged fine-tuning.** A single-output regression head with a sigmoid replaces the pretrained ViT classification head and bounds the relative-thickness prediction. Training uses Smooth L1 for regression. It starts with a frozen backbone and then fine-tunes the backbone at a lower learning rate.

## Training and Inference

- **Training** · Trackside image → YOLOv8n detects shoes and wear marks → crop brake shoe ROIs → generate geometry-based pseudo-labels and flag missing labels for review → train the ViT on paired images and labels.
- **Inference** · New image → detect and crop the brake shoe → predict relative thickness. The web prototype converts the prediction into estimated thickness, remaining distance, and remaining time using configured nominal thickness, maintenance threshold, wear rate, and daily mileage.
- **Comparisons** · The [experiment scripts](experiments/) cover full-image versus ROI inputs, label sources, and regression training strategies.

## Experimental Results

| Task | Metric | Project result |
| --- | --- | --- |
| YOLOv8n brake shoe and wear-mark detection | mAP@50 | ≥ 99.0% |
| Relative thickness regression | MAE (unitless) | Full image 0.043060, brake shoe ROI 0.033234, approximately 22.8% lower MAE |

Original TFDS images and annotations, vehicle maintenance records, and operational model weights are kept internal to the project. The online demo and interface screenshot use synthetic examples.

## Repository Guide

| Module | Purpose |
| --- | --- |
| [`configs/`](configs/) | Data, checkpoint, and training paths |
| [`tools/train.py`](tools/train.py) | YOLOv8n detection training and augmentation |
| [`src/prepare_vit_dataset.py`](src/prepare_vit_dataset.py) | Brake shoe crops, geometric pseudo-labels, and review flags |
| [`src/model_vit.py`](src/model_vit.py) · [`tools/train_vit.py`](tools/train_vit.py) | ViT regression head and staged training |
| [`experiments/`](experiments/) | ROI, label source, and model strategy comparisons |
| [`ui/`](ui/) | PyQt5 desktop and Streamlit web prototypes |

## Streamlit Interface Preview

![Original Streamlit interface running a synthetic example](docs/assets/tfds-streamlit-synthetic-preview.jpg)

*Screenshot of the original Streamlit interface running locally. Detection boxes use preset annotations. The displayed thickness, distance, days, and degradation curve are simulated outputs.*

## Local Setup

Install dependencies from the repository root. Full inference requires authorized model weights. See [`configs/path_config.py`](configs/path_config.py) for the checkpoint locations.

```bash
pip install -r requirements.txt
python ui/main_ui.py
```

Add `src` and `configs` to the Python module search path when launching the web prototype.

```powershell
$env:PYTHONPATH = "$($PWD.Path)/src;$($PWD.Path)/configs"
streamlit run ui/app_v3.py
```

```bash
PYTHONPATH="$PWD/src:$PWD/configs" streamlit run ui/app_v3.py
```
