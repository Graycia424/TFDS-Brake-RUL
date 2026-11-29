"""Paired mark and equal-area control occlusion for a fixed brake shoe ROI."""

import json
import random
from collections import defaultdict
from math import isfinite
from statistics import mean


def occlusion_inputs(image, mark_box, seed, fill=(96, 96, 96)):
    x1, y1, x2, y2 = mark_box
    width, height = image.size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("mark_mask_outside_roi")
    mask_width = x2 - x1
    # Same row, dimensions and fill. Control and mark masks do not overlap.
    starts = list(range(x1 - mask_width + 1)) + list(range(x2, width - mask_width + 1))
    if not starts:
        raise ValueError("no_equal_area_control_region")
    control_x = random.Random(seed).choice(starts)
    control = (control_x, y1, control_x + mask_width, y2)
    marked, masked_control = image.copy(), image.copy()
    marked.paste(fill, mark_box)
    masked_control.paste(fill, control)
    return marked, masked_control, control


def mark_box_in_crop(row, roi, mask_size):
    x, y = json.loads(row["mark_center_xy"])
    width, height = mask_size
    left = round(x - roi[0] - width / 2)
    top = round(y - roi[1] - height / 2)
    return left, top, left + width, top + height


def paired_changes(rows, predict_triplet):
    results = []
    by_group = defaultdict(list)
    for row in rows:
        result = {"sample_key": row["sample_key"], "group": row["group"],
                  "original": None, "mark_occluded": None, "control_occluded": None,
                  "mark_delta": None, "control_delta": None, "absolute_delta_gap": None,
                  "mark_mask_xyxy": "", "control_mask_xyxy": "", "reason": ""}
        try:
            values, mark, control = predict_triplet(row)
            if len(values) != 3 or not all(isfinite(value) for value in values):
                raise ValueError("nonfinite_prediction")
        except ValueError as exc:
            result["reason"] = str(exc)
        else:
            original, mark_hidden, control_hidden = values
            mark_delta, control_delta = mark_hidden - original, control_hidden - original
            gap = abs(mark_delta) - abs(control_delta)
            result.update(original=original, mark_occluded=mark_hidden, control_occluded=control_hidden,
                          mark_delta=mark_delta, control_delta=control_delta, absolute_delta_gap=gap,
                          mark_mask_xyxy=mark, control_mask_xyxy=control)
            by_group[row["group"]].append(gap)
        results.append(result)
    group_means = {group: mean(gaps) for group, gaps in by_group.items()}
    return results, {"total": len(results), "paired": sum(map(len, by_group.values())),
                     "groups": group_means,
                     "mean_group_absolute_delta_gap": mean(group_means.values()) if group_means else None}
