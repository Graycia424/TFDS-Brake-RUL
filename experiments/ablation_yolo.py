"""Detector preprocessing and augmentation comparisons."""

import argparse
import csv
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tfds_detection import yolo_detections
from src.wear_geometry import analyze_detections
from tools.train import AUGMENTATIONS, AUGMENTATION_RUNS, augmentation_settings, train_robust_yolo


def get_vit_input_image(image_path, yolo_model=None, use_roi_crop=True):
    """Return a full image or a validated brake shoe crop in BGR."""
    import cv2

    image = cv2.imread(str(image_path))
    if image is None or not use_roi_crop:
        return image
    if yolo_model is None:
        raise ValueError("A YOLO detector is required for ROI mode")
    result = yolo_model(image, verbose=False)[0]
    geometry = analyze_detections(yolo_detections(result), (image.shape[1], image.shape[0]))
    if geometry.roi is None:
        return None
    x1, y1, x2, y2 = geometry.roi
    return image[y1:y2, x1:x2]


def train_yolo_ablation(experiment_type="all", *, epochs=100, project=AUGMENTATION_RUNS, **kwargs):
    """Train one arm, changing only the selected group of augmentations."""
    return train_robust_yolo(augmentation=experiment_type, name=experiment_type,
                             epochs=epochs, project=project, **kwargs)


def run_experiment_1_plot():
    """Plot the original project's recorded full-image and ROI regression MAE."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Full image", "Brake shoe ROI"], [0.043060, 0.033234],
                  color=["#74A3D4", "#EC7B6B"])
    ax.bar_label(bars, fmt="%.6f", padding=3)
    ax.set(ylabel="MAE (unitless)", ylim=(0, 0.05), title="Historical full-image and ROI results")
    fig.tight_layout()
    fig.savefig("experiment1_yolo_preprocessing.png", dpi=200)
    plt.close(fig)


def augmentation_scores(run_dirs):
    """Read validation mAP@50 at the last epoch recorded by all three comparable runs."""
    import yaml

    if len(run_dirs) != len(AUGMENTATIONS):
        raise ValueError("Supply a run directory for no_spatial, no_mix and all, in that order")
    scores = []
    reference = None
    for variant, directory in zip(AUGMENTATIONS, run_dirs):
        directory = Path(directory)
        with (directory / "args.yaml").open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict) or not {"model", "data", "epochs", "seed", "imgsz", "batch"} <= config.keys():
            raise ValueError(f"{directory}/args.yaml: missing detector training settings")
        settings = augmentation_settings(variant)
        if any(config.get(key) != value for key, value in settings.items()):
            raise ValueError(f"{directory}: training settings do not match the {variant} arm")
        ignored = {"project", "name", "save_dir", *settings}
        controls = {key: value for key, value in config.items() if key not in ignored}
        if reference is not None and controls != reference:
            differing = sorted(key for key in controls.keys() | reference.keys()
                               if controls.get(key) != reference.get(key))
            raise ValueError(f"{directory}: training settings differ: {', '.join(differing)}")
        reference = controls
        with (directory / "results.csv").open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            reader.fieldnames = [key.strip() for key in reader.fieldnames or ()]
            if not {"epoch", "metrics/mAP50(B)"} <= set(reader.fieldnames):
                raise ValueError(f"{directory}/results.csv: missing epoch or metrics/mAP50(B)")
            epochs = {}
            for row in reader:
                epoch, score = int(row["epoch"]), float(row["metrics/mAP50(B)"])
                if epoch in epochs or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"{directory}/results.csv: invalid metric or duplicate epoch {epoch}")
                epochs[epoch] = score
        scores.append(epochs)
    common = set(scores[0]).intersection(*scores[1:])
    if not common:
        raise ValueError("No validation epoch recorded in all three runs")
    epoch = max(common)
    return epoch, [arm[epoch] for arm in scores]


def run_experiment_2_plot(run_dirs=None):
    import matplotlib.pyplot as plt

    if run_dirs is None:
        run_dirs = [AUGMENTATION_RUNS / variant for variant in AUGMENTATIONS]
    epoch, values = augmentation_scores(run_dirs)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["No spatial jitter", "No Mosaic/MixUp", "All augmentations"], values,
                  color=["#A7D398", "#49BAC8", "#EC7B6B"])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(ylabel="Validation mAP@50", ylim=(0, 1.08), title=f"Detector augmentation at epoch {epoch}")
    fig.tight_layout()
    fig.savefig("experiment2_augmentation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", choices=("roi", "augmentation", "both"), default="both")
    parser.add_argument("--augmentation-runs", nargs=3, type=Path,
                        metavar=("NO_SPATIAL_DIR", "NO_MIX_DIR", "ALL_DIR"))
    args = parser.parse_args()
    if args.plot in ("roi", "both"):
        run_experiment_1_plot()
    if args.plot in ("augmentation", "both"):
        try:
            run_experiment_2_plot(args.augmentation_runs)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
