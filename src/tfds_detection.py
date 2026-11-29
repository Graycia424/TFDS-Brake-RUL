"""Load a local brake shoe detector and convert its detections to xyxy records."""

from pathlib import Path

TFDS_CLASSES = {0: "brake_shoe", 1: "markline1", 2: "markline2"}


def load_yolo_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing YOLO checkpoint: {path}")

    from ultralytics import YOLO

    try:
        detector = YOLO(str(path))
        if detector.task != "detect" or detector.names != TFDS_CLASSES:
            raise ValueError(f"Expected TFDS detection classes {TFDS_CLASSES}, got {detector.names}")
    except Exception as exc:
        raise ValueError(f"Unable to load YOLO checkpoint {path}: {exc}") from exc
    return detector


def yolo_detections(result):
    return [(int(box.cls[0]), box.xyxy[0].cpu().tolist()) for box in result.boxes]
