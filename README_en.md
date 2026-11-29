# 🚅 TFDS Railway Brake Shoe Monitoring and RUL Estimation

[中文版](README.md)

**Graycia424 independently designed** this undergraduate innovation project to study brake shoe detection and wear estimation in trackside images of freight trains. The system uses YOLOv8n to locate brake shoes and wear marks, builds training supervision from mark geometry, and uses a Vision Transformer (ViT) to estimate relative thickness from cropped brake shoe images.

**[Open the interactive demo](https://tfds-brake-wear-demo.graycia424.chatgpt.site)** · Explore three synthetic cases in the browser or run the [command-line example](#reproduce-the-synthetic-cases).

![Synthetic demonstration of brake shoe detection, wear-mark measurement, and ViT thickness regression](docs/assets/tfds-brake-shoe-wear-demo.png)

*The figure uses synthetic imagery. On the right, dashed arrows indicate training supervision and solid arrows indicate the image inference path.*

## Key Algorithmic Contributions

1. **Two-stage vision pipeline for small targets.** The detector locates brake shoes and wear marks in the original trackside image. Cropping a region of interest (ROI) lets the thickness model focus on the brake shoe's texture and edges. Detector training uses rotation, translation, brightness perturbation, Mosaic, and MixUp to account for varied viewpoints and imaging conditions.
2. **Semi-automatic labeling with wear marks and maintenance records.** For a clear wear mark, we divide the pixel distance from its center to the nearer vertical edge of the brake shoe box by the box width. This gives a unitless geometric pseudo-label in `[0, 0.5]`. When the mark is obscured, the brake shoe crop is kept for offline review alongside installation and maintenance records. Once labeled, these crops can be used to train the ViT alongside clear-mark examples. The public script exposes the review status and CSV label interface.
3. **Bounded thickness regression with staged fine-tuning.** A single-output regression head with a sigmoid replaces the pretrained ViT classification head and bounds the relative-thickness prediction. Training uses Smooth L1 for regression. It starts with a frozen backbone and then fine-tunes the backbone at a lower learning rate.

## Training and Inference

- **Training** · Trackside image → YOLOv8n detects shoes and wear marks → crop brake shoe ROIs → generate geometry-based pseudo-labels and flag missing labels for review → train the ViT on paired images and labels.
- **Inference** · New image → detect and crop the brake shoe → predict relative thickness. The field-image mode displays a unitless output. Conversion to millimeters requires calibration against measured thickness. The Streamlit demo uses preset thickness and wear assumptions to illustrate remaining distance, days, and a wear curve.
- **Comparisons** · The [experiment scripts](experiments/) cover full-image versus ROI inputs, label sources, and regression training strategies.

## Reproduce the Synthetic Cases

Run from the repository root with Python alone.

```bash
python examples/synthetic_label_demo.py
```

The script uses the same preset boxes as the online demo and the [geometry function](src/wear_geometry.py) used in data preparation. In the clear case, the mark is 45 pixels from the nearer edge of a 112-pixel box, giving a score of `0.401786`. The occluded case retains the ROI for review. A missed shoe detection stops measurement.

After installing the dependencies, run `python -m unittest discover -s tests -v` to check CSV missing values, image–target alignment, vehicle grouping, paired error and coverage, equal-area occlusion and invalid checkpoints.

## Experimental Results

| Task | Metric | Historical result |
| --- | --- | --- |
| YOLOv8n brake shoe and wear-mark detection | mAP@50 | ≥ 99.0% |
| Relative thickness regression with full-image and brake shoe ROI inputs | MAE (unitless) | Full image 0.043060, brake shoe ROI 0.033234, approximately 22.8% lower MAE |

The [original project README](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/README.md#L34-L40) reports the detection result after 150 epochs. The [original regression comparison](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/experiments/ablation_yolo.py#L71-L76) reports MAE on the normalized `remain_ratio` target. The [evaluation script at the time](https://github.com/Graycia424/TFDS-Brake-RUL/blob/b2ea1f71be9072b5c5a84c0e7db06243e5238d55/experiments/run_yolo_ablation.py#L100-L119) read samples from the label CSV by default. The sample count and vehicle split for that run are undocumented. The grouped evaluation added later holds out vehicles and compares both inputs on common test samples.

In the project designer’s experience, supplementing geometric labels with maintenance records can improve relative thickness estimates over training with geometric labels alone. Quantifying that gain requires evaluating both labeling strategies against independent thickness measurements from the same brake shoes.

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

*Synthetic demonstration of the early Streamlit prototype, archived in [this revision](https://github.com/Graycia424/TFDS-Brake-RUL/commit/0fdfe4f7e932a68fb07bfac46d2aa2580e6af412). The boxes use preset annotations. Thickness, distance, days, and the wear curve are simulated. The commands below start the current interface.*

## Run Locally

```bash
pip install -r requirements.txt
streamlit run ui/app_v3.py
```

Streamlit opens in synthetic demo mode. Switch among the three cases in the sidebar. Field-image inference and the desktop prototype (`python ui/main_ui.py`) default to `vit_roi_best.pth`, selected by grouped validation loss. Both interfaces display the selected checkpoint and let you explicitly select the early demo checkpoint, `vit_demo_best.pth`, selected by training loss on all labeled samples. See [checkpoint paths](configs/path_config.py).

The [training and evaluation guide](docs/evaluation.md) covers split manifests, label fields, MAE on common test samples, coverage over the full test split, and the paired occlusion diagnostic.
