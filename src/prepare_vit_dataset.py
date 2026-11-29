"""Export brake shoe ROI crops and uncalibrated wear-geometry labels."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import TRAIN_IMAGES_DIR, VIT_IMAGES_DIR, VIT_LABELS_CSV, get_latest_yolo_best
from src.sample_manifest import IMAGE_SUFFIXES
from src.tfds_detection import load_yolo_checkpoint, yolo_detections
from src.wear_geometry import Geometry, analyze_detections

FIELDS = ("filename", "remain_ratio", "side", "status", "sample_key", "source_filename",
          "roi_xyxy", "mark_center_xy", "edge_distance_px", "geometry_score", "label_source", "reason")


def export_labels(source, crops, labels, detect):
    from PIL import Image

    paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No source images: {source}")
    crops.mkdir(parents=True, exist_ok=True)
    labels.parent.mkdir(parents=True, exist_ok=True)
    stem_counts = {}
    for path in paths:
        stem_counts[path.stem.casefold()] = stem_counts.get(path.stem.casefold(), 0) + 1
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=labels.parent, suffix=".tmp", delete=False,
                            mode="w", encoding="utf-8", newline="") as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for path in paths:
                roi_name = ""
                try:
                    with Image.open(path) as opened:
                        image = opened.convert("RGB")
                except OSError:
                    result = Geometry(None, "Unavailable", "image_unreadable")
                else:
                    boxes = detect(image)
                    result = analyze_detections(boxes, image.size)
                    if result.roi is not None:
                        # Keep legacy crop names for unique stems.
                        stem = path.stem if (stem_counts[path.stem.casefold()] == 1
                                             and "%" not in path.stem) else path.name.replace("%", "%25").replace(".", "%2E")
                        roi_name = f"{stem}_roi.jpg"
                        image.crop(result.roi).save(crops / roi_name)
                score = result.score
                writer.writerow({
                    "filename": roi_name, "remain_ratio": round(score, 4) if score is not None else -1.0,
                    "side": result.side, "status": result.status, "sample_key": path.name,
                    "source_filename": path.name, "roi_xyxy": json.dumps(result.roi) if result.roi else "",
                    "mark_center_xy": json.dumps(result.mark_center) if result.mark_center else "",
                    "edge_distance_px": result.edge_distance_px, "geometry_score": score,
                    "label_source": "geometry" if score is not None else "", "reason": result.reason,
                })
                print(f"{path.name}: {result.status} {result.reason}")
            file.close()
            temporary.replace(labels)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=TRAIN_IMAGES_DIR)
    parser.add_argument("--crops", type=Path, default=VIT_IMAGES_DIR)
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--yolo", type=Path)
    args = parser.parse_args()
    weights = args.yolo or get_latest_yolo_best()
    if not weights.is_file():
        parser.error(f"Missing YOLO checkpoint: {weights}")
    try:
        model = load_yolo_checkpoint(weights)
        export_labels(args.source, args.crops, args.labels,
                      lambda image: yolo_detections(model.predict(image, conf=0.5, verbose=False)[0]))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
