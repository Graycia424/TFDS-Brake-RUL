"""Synthetic run summaries for the two public ablation plotting paths."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.ablation_yolo import augmentation_scores
from tools.plot_ablations import read_runs
from tools.train import AUGMENTATIONS, augmentation_settings


class AblationReportTests(unittest.TestCase):
    def test_label_comparison_requires_the_same_samples_and_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            common = dict(ratio=0.0, seed=42, validation_sha256="validation-set",
                          labels_sha256="labels", manifest_sha256="split", validation_eligible=3,
                          target="actual_ratio", epochs=1, pretrained=False, train_drawn=4,
                          training_keys_sha256="training-draws")
            first = dict(common, strategy="geometry_only", best_validation_mae=0.25)
            second = dict(common, strategy="fusion", best_validation_mae=0.31)
            (root / "geometry_only_0.0_42.json").write_text(json.dumps(first))
            path = root / "fusion_0.0_42.json"
            path.write_text(json.dumps(second))
            runs = read_runs(root, 42, ratio=0.0)
            self.assertEqual(runs["fusion", 0.0]["best_validation_mae"], 0.31)
            for key, changed in (("training_keys_sha256", "other-draws"),
                                 ("validation_sha256", "other-targets"), ("train_drawn", 5)):
                with self.subTest(key=key):
                    path.write_text(json.dumps({**second, key: changed}))
                    with self.assertRaises(ValueError):
                        read_runs(root, 42, ratio=0.0)

    def test_detector_uses_the_last_common_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs = []
            for index, arm in enumerate(AUGMENTATIONS):
                run = root / arm
                run.mkdir()
                dirs.append(run)
                config = dict(model="fixture.yaml", data="fixture/data.yaml", epochs=2,
                              seed=0, imgsz=64, batch=2, **augmentation_settings(arm))
                (run / "args.yaml").write_text(json.dumps(config))
                with (run / "results.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(("epoch", "metrics/mAP50(B)"))
                    writer.writerow((1, index / 4))
                    if index != 1:
                        writer.writerow((2, 0.75))
            epoch, scores = augmentation_scores(dirs)
            self.assertEqual(epoch, 1)
            self.assertEqual(list(scores), [0.0, 0.25, 0.5])
            config["seed"] = 17
            (dirs[-1] / "args.yaml").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                augmentation_scores(dirs)
