"""Training-only sampling for the label-source ablation."""

import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.occlusion import mark_box_in_crop, occlusion_inputs
from src.regression_data import RegressionDataset, labeled_images
from src.sample_manifest import load_labels, roi_image

STRATEGIES = {"geometry_only": "ratio_geometry", "ledger_only": "ratio_ledger", "fusion": "ratio_fusion"}


class AblationDataset(RegressionDataset):
    def __init__(self, csv_file, strategy="fusion", hard_sample_ratio=None, *,
                 rows=None, images=None, seed=42, transform=None, occlusion=None, mask_size=None,
                 train_draws=None):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown label strategy: {strategy}")
        if hard_sample_ratio is not None and not 0 <= hard_sample_ratio <= 1:
            raise ValueError("Hard sample ratio must be in [0, 1]")
        if train_draws is not None and (train_draws < 1 or hard_sample_ratio is None):
            raise ValueError("--train-draws must be positive and requires --ratio")
        if rows is None:
            rows = load_labels(csv_file, required=())
        images = images if images is not None else Path(csv_file).parent / "images"
        column = STRATEGIES[strategy]
        if rows and column not in rows[0]:
            if strategy != "geometry_only" or "remain_ratio" not in rows[0] or "status" not in rows[0]:
                raise ValueError(f"{csv_file}: missing required label column {column}")
            # A legacy ROI export can attest geometry labels via its status.
            rows = [{**row, column: (row.get("geometry_score") or row["remain_ratio"])
                     if row["status"] == "Auto_Calculated" else ""} for row in rows]

        eligible, self.omitted = labeled_images(rows, column, lambda row: roi_image(row, images))
        samples = eligible
        if hard_sample_ratio is not None and eligible:
            easy = [sample for sample in eligible if not sample.hard]
            hard = [sample for sample in eligible if sample.hard]
            if strategy == "geometry_only" and hard_sample_ratio > 0 and not hard:
                raise ValueError("No difficult training samples have geometry labels; choose --ratio 0")
            if any(row.get("split", "train") != "train" for row in rows):
                raise ValueError("Only training rows may be resampled")
            budget = len(eligible) if train_draws is None else train_draws
            hard_count = round(budget * hard_sample_ratio)
            easy_count = budget - hard_count
            if (hard_count and not hard) or (easy_count and not easy):
                raise ValueError("Cannot realize the requested training ratio with available label/image pairs")
            rng = random.Random(seed)
            samples = rng.choices(easy, k=easy_count) + rng.choices(hard, k=hard_count)
            rng.shuffle(samples)
        self.eligible_count = len(eligible)
        masks = {}
        if occlusion is not None:
            if occlusion not in ("mark", "control") or not mask_size or min(mask_size) <= 0:
                raise ValueError("Configured occlusion requires mark/control and positive mask dimensions")
            keys = {sample.sample_key for sample in samples}
            for row in rows:
                key = row["sample_key"]
                if key in keys and row["roi_xyxy"] and row["mark_center_xy"]:
                    roi = json.loads(row["roi_xyxy"])
                    masks[key] = mark_box_in_crop(row, roi, mask_size)
            if not masks:
                raise ValueError("No eligible mark-centered masks in training samples")

        def prepare(image, sample):
            box = masks.get(sample.sample_key)
            if box is None:
                return image
            try:
                marked, control, _ = occlusion_inputs(image, box, f"{seed}:{sample.sample_key}")
            except ValueError as exc:
                raise ValueError(f"{sample.sample_key}: {exc}") from exc
            return marked if occlusion == "mark" else control

        self.masked_draws = sum(sample.sample_key in masks for sample in samples)
        super().__init__(samples, transform, prepare=prepare if occlusion else None)


def run_experiment_3_plot(results=None, seed=42, ratio=0.0):
    from tools.plot_ablations import DEFAULT_RESULTS, plot_data_strategy_bar

    plot_data_strategy_bar(results or DEFAULT_RESULTS, seed, ratio, "experiment3_annotation_strategy.png")


def run_experiment_4_plot(results=None, seed=42):
    from tools.plot_ablations import DEFAULT_RESULTS, plot_hard_ratio_line

    plot_hard_ratio_line(results or DEFAULT_RESULTS, seed, "experiment4_hard_samples.png")


if __name__ == "__main__":
    from tools.plot_ablations import main

    main("experiment3_annotation_strategy.png", "experiment4_hard_samples.png")
