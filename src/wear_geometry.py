"""Geometry shared by TFDS data preparation, evaluation and the synthetic demo."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Geometry:
    roi: tuple[int, int, int, int] | None
    status: str
    reason: str = ""
    side: str = "unknown"
    mark_center: tuple[float, float] | None = None
    edge_distance_px: float | None = None
    score: float | None = None


def clip_roi(box, image_size):
    """Clip an xyxy detection to the image and reject an empty pixel crop."""
    if len(box) != 4 or not all(isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = map(int, box)
    width, height = image_size
    roi = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    return roi if roi[0] < roi[2] and roi[1] < roi[3] else None


def _contains(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def measure_wear(roi, marks, other_rois=()):
    """Use (class_id, xyxy) marks attributable to the selected shoe."""
    review = "Needs_Manual_Label"
    centers = {}
    for cls, box in marks:
        if len(box) != 4 or not all(isfinite(value) for value in box):
            continue
        a, b, c, d = box
        if a >= c or b >= d:
            continue
        x, y = (a + c) / 2, (b + d) / 2
        if not _contains(roi, x, y):
            continue
        if cls in centers or any(_contains(other, x, y) for other in other_rois):
            return Geometry(roi, review, "ambiguous_mark")
        centers[cls] = x, y
    if not centers:
        return Geometry(roi, review, "mark_outside_roi" if marks else "mark_missing")

    x1, _, x2, _ = roi
    mid = (x1 + x2) / 2
    xs, ys = zip(*centers.values())
    if min(xs) < mid < max(xs):
        return Geometry(roi, review, "ambiguous_mark")
    x, y = sum(xs) / len(xs), sum(ys) / len(ys)
    side = "left" if x < mid else "right"
    distance = min(x - x1, x2 - x)
    return Geometry(roi, "Auto_Calculated", side=side, mark_center=(x, y),
                    edge_distance_px=distance, score=distance / (x2 - x1))


def analyze_detections(detections, image_size):
    """Select the unique largest valid class-0 shoe, then associate marks."""
    shoes = [box for cls, box in detections if cls == 0]
    rois = sorted({roi for box in shoes if (roi := clip_roi(box, image_size))},
                  key=_area, reverse=True)
    if not rois:
        return Geometry(None, "Unavailable", "invalid_roi" if shoes else "shoe_not_detected")
    if len(rois) > 1 and _area(rois[0]) == _area(rois[1]):
        return Geometry(None, "Unavailable", "ambiguous_shoe")
    marks = [(cls, box) for cls, box in detections if cls in (1, 2)]
    return measure_wear(rois[0], marks, rois[1:])
