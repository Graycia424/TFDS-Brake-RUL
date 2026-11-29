"""Measure checkpoint input sensitivity on fixed held-out ROIs."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import LOGS_DIR, TRAIN_IMAGES_DIR, VIT_LABELS_CSV, VIT_ROI_BEST_PTH
from src.occlusion import mark_box_in_crop, occlusion_inputs, paired_changes
from src.sample_manifest import load_labels, partition, source_image
from src.vit_inference import load_vit_checkpoint, vit_transform
from src.wear_geometry import clip_roi


def run_pairs(rows, originals, predict, mask_size, seed):
    from PIL import Image

    def triplet(row):
        if not row["roi_xyxy"]:
            raise ValueError("missing_fixed_roi")
        if not row["mark_center_xy"]:
            raise ValueError("missing_mark_center")
        try:
            with Image.open(source_image(row, originals)) as opened:
                image = opened.convert("RGB")
        except OSError as exc:
            raise ValueError("image_unreadable") from exc
        box = clip_roi(json.loads(row["roi_xyxy"]), image.size)
        if box is None:
            raise ValueError("invalid_roi")
        roi = image.crop(box)
        mark_box = mark_box_in_crop(row, box, mask_size)
        mark, control, control_box = occlusion_inputs(roi, mark_box, f"{seed}:{row['sample_key']}")
        try:
            values = [predict(frame) for frame in (roi, mark, control)]
        except RuntimeError as exc:
            raise ValueError("regressor_failed") from exc
        return values, mark_box, control_box

    return paired_changes(rows, triplet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--manifest", type=Path, default=VIT_LABELS_CSV.with_name("split_manifest.csv"))
    parser.add_argument("--originals", type=Path, default=TRAIN_IMAGES_DIR)
    parser.add_argument("--checkpoint", type=Path, default=VIT_ROI_BEST_PTH)
    parser.add_argument("--mask-width", type=int, required=True)
    parser.add_argument("--mask-height", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=LOGS_DIR / "occlusion_pairs.csv")
    args = parser.parse_args()
    if min(args.mask_width, args.mask_height) <= 0:
        parser.error("Mask dimensions must be positive")

    try:
        rows = partition(load_labels(args.labels, required=("roi_xyxy", "mark_center_xy")), args.manifest)["test"]
        model = load_vit_checkpoint(args.checkpoint)
        transform = vit_transform()

        import torch

        def predict(image):
            with torch.inference_mode():
                return model(transform(image).unsqueeze(0)).item()

        size = args.mask_width, args.mask_height
        records, summary = run_pairs(rows, args.originals, predict, size, args.seed)
        summary.update(manifest=str(args.manifest), checkpoint=str(args.checkpoint),
                       seed=args.seed, mask_size_px=size, measurement="model_output_sensitivity")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
