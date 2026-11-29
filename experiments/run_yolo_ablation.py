"""Evaluate ROI versus full-image regression or train a detector augmentation arm."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import (LOGS_DIR, TRAIN_IMAGES_DIR, VIT_FULL_BEST_PTH, VIT_LABELS_CSV,
                                 VIT_ROI_BEST_PTH, get_latest_yolo_best)
from src.paired_evaluation import evaluate
from src.sample_manifest import label_value, load_labels, partition, source_image
from src.vit_inference import load_vit_checkpoint, vit_transform
from src.tfds_detection import load_yolo_checkpoint, yolo_detections
from src.wear_geometry import analyze_detections
from tools.train import AUGMENTATIONS, AUGMENTATION_RUNS, add_training_arguments


def evaluate_images(rows, originals, detect, predict_roi, predict_full):
    from PIL import Image

    # Cache only the current sample. All methods share the same original and detection.
    cached_key, cached = None, None

    def observation(row):
        nonlocal cached_key, cached
        if row["sample_key"] != cached_key:
            cached_key = row["sample_key"]
            path = source_image(row, originals)
            try:
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
            except OSError:
                cached = None, None, "image_unreadable"
            else:
                try:
                    geometry = analyze_detections(detect(image), image.size)
                except (RuntimeError, ValueError):
                    cached = image, None, "detector_failed"
                else:
                    cached = image, geometry, geometry.reason
        return cached

    def geometry_score(row):
        _, geometry, reason = observation(row)
        return (geometry.score, reason) if geometry is not None else (None, reason)

    def regress(predict, image):
        try:
            return predict(image), ""
        except (RuntimeError, ValueError):
            return None, "regressor_failed"

    def roi(row):
        image, geometry, reason = observation(row)
        if geometry is None or geometry.roi is None:
            return None, reason
        return regress(predict_roi, image.crop(geometry.roi))

    def full(row):
        image, _, _ = observation(row)
        return regress(predict_full, image) if image is not None else (None, "image_unreadable")

    return evaluate(rows, {"geometry": geometry_score, "roi": roi, "full": full})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("exp1", "exp2"), default="exp1")
    parser.add_argument("--augmentation", choices=AUGMENTATIONS, default="all")
    parser.add_argument("--yolo", type=Path, help="Detector checkpoint for exp1")
    parser.add_argument("--roi-weights", type=Path, default=VIT_ROI_BEST_PTH)
    parser.add_argument("--full-weights", type=Path, default=VIT_FULL_BEST_PTH)
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--manifest", type=Path, default=VIT_LABELS_CSV.with_name("split_manifest.csv"))
    parser.add_argument("--originals", type=Path, default=TRAIN_IMAGES_DIR)
    parser.add_argument("--target", default="actual_ratio", help="Independent reference ratio")
    parser.add_argument("--output", type=Path, default=LOGS_DIR / "ablation_yolo_paired.csv")
    training = parser.add_argument_group("exp2 detector training")
    add_training_arguments(training, epochs=100, project=AUGMENTATION_RUNS)
    args = parser.parse_args()
    if args.task == "exp2":
        from experiments.ablation_yolo import train_yolo_ablation

        if args.yolo is not None:
            parser.error("--yolo loads the detector for exp1; use --model to initialize exp2")
        train_yolo_ablation(args.augmentation, data=args.data, model=args.model, epochs=args.epochs,
                            imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                            device=args.device, seed=args.seed, project=args.project)
        return

    try:
        rows = partition(load_labels(args.labels, required=(args.target,)), args.manifest)["test"]
        for row in rows:
            row["target"] = label_value(row, args.target)

        detector_path = args.yolo or get_latest_yolo_best()
        for name, path in (("YOLO", detector_path), ("ROI ViT", args.roi_weights), ("full ViT", args.full_weights)):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {name} checkpoint: {path}")

        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        roi_model = load_vit_checkpoint(args.roi_weights, device)
        full_model = load_vit_checkpoint(args.full_weights, device)
        detector = load_yolo_checkpoint(detector_path)
        transform = vit_transform()

        def predict(model, image):
            with torch.inference_mode():
                return model(transform(image).unsqueeze(0).to(device)).item()

        records, summary = evaluate_images(
            rows, args.originals,
            lambda image: yolo_detections(detector.predict(image, conf=0.5, verbose=False)[0]),
            lambda image: predict(roi_model, image), lambda image: predict(full_model, image),
        )
        summary.update(target=args.target, manifest=str(args.manifest),
                       checkpoints={"geometry": str(detector_path), "roi": str(args.roi_weights),
                                    "full": str(args.full_weights)})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
