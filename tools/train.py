"""Train the TFDS brake-shoe and wear-mark detector."""

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import DATA_YAML, ROOT_DIR


DETECT_RUNS = ROOT_DIR / "runs" / "detect"
AUGMENTATION_RUNS = ROOT_DIR / "runs" / "yolo_augmentation"
SPATIAL = {"degrees": 15.0, "translate": 0.2, "scale": 0.5, "fliplr": 0.5}
MIXING = {"mosaic": 1.0, "mixup": 0.2}
AUGMENTATIONS = ("no_spatial", "no_mix", "all")


def add_training_arguments(parser, *, epochs=150, project=DETECT_RUNS):
    parser.add_argument("--data", type=Path, default=DATA_YAML, help="YOLO dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Initial checkpoint or model YAML")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", help="For example cpu or 0 (default: automatic)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=project, help="Training output directory")


def augmentation_settings(variant):
    if variant not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation variant: {variant}")
    spatial = dict.fromkeys(SPATIAL, 0.0) if variant == "no_spatial" else SPATIAL
    mixing = dict.fromkeys(MIXING, 0.0) if variant == "no_mix" else MIXING
    return {**spatial, **mixing}


def train_robust_yolo(*, data=DATA_YAML, model="yolov8n.pt", epochs=150, imgsz=640,
                      batch=8, workers=2, device=None, seed=0, project=DETECT_RUNS,
                      augmentation="all", name="train"):
    data = Path(data).resolve(strict=True)
    settings = augmentation_settings(augmentation)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
    from ultralytics import YOLO

    detector = YOLO(str(model))
    detector.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, workers=workers,
                   device=device, seed=seed, project=str(Path(project).resolve()), name=name,
                   hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, dropout=0.1, patience=50, **settings)
    return detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    train_robust_yolo(**vars(parser.parse_args()))
