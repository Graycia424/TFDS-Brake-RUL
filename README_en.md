# 🚅 TFDS Railway Brake Shoe Intelligent Monitoring & RUL Prediction System

[中文版 (Chinese Version)](README.md)

<!-- 📸[Image/Video Placeholder 1]: Add a screenshot or GIF of the final client UI here, demonstrating the prediction effect -->
*(Effect Preview Image/GIF Placeholder)*

## ⚠️ Confidentiality Statement
> This project is a cooperative laboratory research topic. Due to the involvement of real railway traffic safety monitoring data (TFDS images and vehicle maintenance logs), there is a strict confidentiality agreement.
> **Therefore, this open-source repository cannot provide the original dataset (high-resolution images with sensitive vehicle identifiers and annotations), the real business model weights trained (.pt / .pth), or the complete real maintenance log tables.**
> 
> This repository is mainly for **technical communication and engineering architecture demonstration**. Paths containing sensitive information in the code have been desensitized. The open-source content covers:
> 1. The core architecture of the YOLOv8 and ViT two-stage pipeline network and its supporting training scripts.
> 2. Custom data augmentation and Hard Sample Mining pipeline tailored for extreme surveillance perspectives.
> 3. Complete ablation study designs for multi-source data alignment, customized loss functions, etc.
> 4. Industrial-grade client system source code based on PyQt / Dash.

## 📄 Abstract
As a critical consumable for train braking systems, the wear status of brake shoes is directly related to operational safety. Traditional Train Fault Detection Systems (TFDS) rely on manual image inspection, which suffers from low efficiency and high subjectivity. We propose an intelligent monitoring and RUL (Remaining Useful Life) prediction system based on a two-stage deep learning architecture (YOLOv8 + ViT) combined with multi-source maintenance data fusion. 

First, a lightweight **YOLOv8n** model precisely locates the brake shoes and indicator marklines in complex backgrounds. Second, to address the small-sample challenge, we designed a semi-automatic annotation algorithm based on geometric priors and introduced data cleaning techniques using historical maintenance records to construct a high-quality RUL dataset. Finally, we improved the **Vision Transformer (ViT)** architecture by introducing a customized Sigmoid regression head and a robust SmoothL1 loss function to achieve precise wear ratio regression, inferring the actual remaining useful life. Experiments show that the system has extremely strong robustness under extreme working conditions, effectively improving inspection efficiency and prediction accuracy.

## 🏗️ System Architecture

<!-- 📸[Image Placeholder 2]: It is recommended to add a system processing flowchart or two-stage architecture diagram (YOLO Detection -> Crop -> ViT Evaluation) drawn with Visio/PPT here -->
*(Business Process/Architecture Diagram Placeholder)*

The system adopts a hybrid "**Two-Stage Vision Recognition + Multi-source Data-Driven**" architecture, divided into the following core modules:

1.  **Target Localization & Background Filtering (YOLOv8 Spatial Perception Layer)**: Precisely detects and crops the brake shoe and critical indicator lines from high-resolution images, completely eliminating interference from wheels, rails, and background noise. It applies morphological and spatial obfuscation perturbations within tolerance ranges during training, with mAP@50 consistently reaching over 99.0%.

2.  **Multi-source Data Alignment & Hard Sample Mining**: Calculates physical pixel distances based on YOLO-detected markline coordinates to automatically deduce the remaining thickness ratio (0~1). When the lines are obscured by mud or heavily worn, the system introduces **vehicle historical maintenance records, assembly time, and recent operating mileage**, back-calculating the true wear ratio via interpolation and geometric inference, which massively expands the training sample pool.

3.  **Wear Regression & Life Prediction (Physically-Constrained Improved ViT)**: Freezes part of the pre-trained encoder layers to prevent overfitting, refitting the output end to a Linear+Sigmoid structure to perfectly match the [0,1] wear interval. Meanwhile, it replaces standard MSE with SmoothL1Loss (Huber Loss), applying linear penalties for large errors to avoid gradient explosion caused by noisy labels, and squared penalties for small errors to approach the true value.

## 💡 Technical Highlights (Core Innovations)

### 1. High-Precision Localization with YOLOv8
In actual TFDS images, the brake shoe only occupies a tiny pixel fraction of the whole image.
*   **Lightweight Design**: Uses **YOLOv8n (Nano)**, which has a small parameter size and extremely fast inference.
*   **Robustness Enhancement Training**:
    *   **Spatial Morphological Perturbation**: Introduces `degrees=15.0` (±15° random rotation) and `translate=0.2` (20% random translation) to simulate camera installation tolerances and train vibrations.
    *   **Image Content Obfuscation**: Enables `mosaic=1.0` and `mixup=0.2` to improve recognition under extreme blurring, overlapping, and sudden lighting changes.
*   **Performance**: After 150 Epochs of training, mAP@50 stabilized at over **99.0%**, ensuring the cropped patches sent to the second stage are pure.

### 2. Multi-source Data (Ledger) Two-Stage Fusion & RUL Dataset Construction
To solve the lack of ground-truth "life labels", a semi-automated annotation pipeline was developed. The maintenance ledger data plays a core dual-stage role supporting the entire system:
*   **Offline Training Phase (Hard Sample Mining)**: When YOLO extracts ROIs that are extremely blurry, or where marklines are completely obscured by mud or worn out (`Needs_Manual_Label`), the system reads structured data like **vehicle historical maintenance logs, assembly times, and recent operating mileage**. It interpolates and back-calculates the true wear ratio, saving these "discarded images" and feeding them to ViT. This forces the model to learn global hidden features (rust texture, shadow thickness), significantly raising its upper limit against harsh conditions.
*   **Online Inference Phase (UI End Pre-warning)**: When the trained ViT outputs a wear ratio prediction (e.g., 0.45) for a new incoming image, the frontend reads the `history_records.csv` ledger in real time. It combines this percentage with business contexts like the train's average daily mileage, translating a single fraction into industrial actionable metrics: **Remaining Usable Mileage** and **Estimated Remaining Days**, completing the business loop.
*   **Automatic Geometric Annotation (Normal Condition)**: Under regular conditions, it merely calculates physical pixel distances based on YOLO-detected markline coordinates to deduce the 0~1 thickness ratio as a baseline label.

### 3. Life Prediction Based on Improved ViT
Compared to traditional CNNs, ViT (Vision Transformer) handles local occlusion problems much better through its global Self-Attention mechanism.
*   **Freeze Encoder**: Freezes ViT pre-trained parameters to prevent overfitting on small samples.
*   **Physically-Constrained Regression Head**: Modifies the output layer to `nn.Linear + nn.Sigmoid()`. The `Sigmoid` function perfectly constrains the output to the [0, 1] wear ratio interval, avoiding out-of-bounds or negative values.
*   **Robust Loss Function**: Adopts **SmoothL1Loss (Huber Loss)**. It provides a linear penalty when the error is large (avoiding gradient explosion from abnormal labels), and a squared penalty when the error is small (converging to true values).

## 📂 File Structure

This project follows standard engineering practices, divided into dedicated sub-modules:

```text
github_export/
├── configs/                     # Configuration Control Module (Desensitized)
│   ├── data.yaml                # YOLO dataset and category management
│   ├── hyp.yaml                 # Model hyperparameters dictionary
│   └── path_config.py           # Centralized dependency path constants
├── src/                         # Core Algorithm Processing Module
│   ├── model_vit.py             # Custom ViT regression model architecture definition
│   ├── prepare_vit_dataset.py   # Pipeline from YOLO perception to ViT ROI cropping
│   └── generate_full_labels.py  # Full-image label mapping and conversion script
├── experiments/                 # Systematic Ablation Study Evaluation Module
│   ├── ablation_yolo.py         # YOLO stage pre-processing and detection evaluation
│   ├── ablation_vit_model.py    # ViT loss function and regression flow design validation
│   ├── run_yolo_ablation.py     # YOLO ablation study launch engine
│   ├── run_data_ablation.py     # Label cleaning and multi-source label fusion exploration
│   └── run_vit_ablation.py      # ViT architecture and strategy comparison engine
├── tools/                       # Toolkits for Training Loop and Convergence Analysis
│   ├── train.py                 # Main YOLO training launcher
│   ├── train_vit*.py            # ViT training scripts (ROI-specific and full-view)
│   ├── plot_loss.py             # Offline loss function comparison visualization
│   └── plot_convergence.py      # Core convergence status tracking plotting
└── ui/                          # GUI and Application Presentation Layer
    ├── main_ui.py               # Desktop integrated presentation main entry (PyQt5)
    └── app_v3.py                # Streamlit experiment and presentation logic
```

## 🚀 Quick Start & Auditing Guide

*Due to strict desensitization and confidentiality limits, it is currently impossible to load the actual image model flow. Below is the local development reading and frontend UI dummy-run process:*

```bash
# 1. Environment Preparation (CUDA accelerated environment recommended)
pip install -r requirements.txt

# 2. Desktop UI Framework Preview (No model loaded demonstration)
python ui/main_ui.py

# 3. Web Application UI Preview
streamlit run ui/app_v3.py

# 4. Core Technology Pipeline Quick Reading Guide (Recommended Order):
#   A. Check model architecture and feature extraction innovation: Read src/model_vit.py
#   B. Check cross-modal data alignment based on maintenance logs: Read src/prepare_vit_dataset.py
#   C. Check the rigorousness of system demonstration and metrics: Read experiments/run_vit_ablation.py
```

## 📊 Experimental Results

<!-- 📸[Chart Placeholder 3]: 
      1. Suggested to provide 1-2 convergence line charts of [Different Loss Functions/Different Strategies] generated via plot_loss.py.
      2. Suggested to provide 1 bar chart for [mAP or MAE/RMSE Evaluation Metrics Comparison] under different ablation strategies.
      3. WARNING: Do NOT display real original images of train brake shoes containing clear carriage numbers, inscriptions, or potential secrets here! You can use localized grayscale patches with heavy Gaussian blur instead. -->
*(Ablation Study Metrics / Convergence Curve Charts Placeholder)*

Based on comparative evaluations under severe working condition validation sets:
*   **Surge in Anti-noise Capability**: Using the combined **SmoothL1** under fine-tuning with a small learning rate, the prediction jitter (MAE error) on high-noise samples (like thick mud and excessive wear) is significantly lower than the original MSE design.
*   **Global Texture Extraction and Inference Advantage**: Targeting "markless, extremely blurry" boundary scenarios, compared to traditional CNN architectures based on pooling/down-sampling, the **ViT** loaded with a global self-attention mechanism showcased extremely strong topological cognitive capabilities. Its inferred outputs maintain a high convergence consistency with manually verified maintenance log trajectories.

