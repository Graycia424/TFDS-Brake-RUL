"""Synthetic regression checks for TFDS label and evaluation paths."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from examples.synthetic_label_demo import CASES, IMAGE_SIZE
from experiments.ablation_dataset import AblationDataset
from experiments.run_occlusion import run_pairs
from experiments.run_yolo_ablation import evaluate_images
from src.prepare_vit_dataset import export_labels
from src.sample_manifest import build_manifest, label_value, load_labels, partition
from src.vit_inference import load_vit_checkpoint
from src.wear_geometry import analyze_detections


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class GeometryTests(unittest.TestCase):
    def test_public_cases(self):
        clear, occluded, missed = [
            analyze_detections(boxes, IMAGE_SIZE) for boxes, _ in CASES.values()
        ]
        self.assertEqual(clear.status, "Auto_Calculated")
        self.assertEqual(clear.mark_center, (593, 541))
        self.assertEqual(clear.edge_distance_px, 45)
        self.assertAlmostEqual(clear.score, 45 / 112)
        self.assertEqual(occluded.roi, (552, 146, 843, 803))
        self.assertEqual(occluded.status, "Needs_Manual_Label")
        self.assertEqual(missed.reason, "shoe_not_detected")

    def test_bounds_and_candidate_association(self):
        shoe = (0, (0, 0, 10, 10))
        outside = (1, (2, 11, 4, 13))
        left = (1, (1, 1, 3, 3))
        right = (2, (7, 1, 9, 3))
        overlap = (0, (0, 0, 4, 4))
        self.assertEqual(analyze_detections([shoe, outside], (20, 20)).reason, "mark_outside_roi")
        self.assertEqual(analyze_detections([shoe, left, right], (20, 20)).reason, "ambiguous_mark")
        self.assertEqual(analyze_detections([shoe, left, overlap], (20, 20)).reason, "ambiguous_mark")
        self.assertEqual(analyze_detections([(0, (20, 1, 24, 5))], (20, 20)).reason, "invalid_roi")
        center = (1, (4, 1, 6, 3))
        self.assertEqual(analyze_detections([shoe, center], (20, 20)).score, 0.5)
        edge = (1, (-1, 1, 1, 3))
        self.assertEqual(analyze_detections([shoe, edge], (20, 20)).score, 0.0)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.originals = self.root / "originals"
        self.originals.mkdir()

    def test_export_uses_source_keys_and_retains_failed_rows(self):
        for channel, name in enumerate(("same.jpg", "same.png", "miss.png", "clear.png")):
            Image.new("RGB", (20, 20), (channel * 60,) * 3).save(self.originals / name)
        (self.originals / "invalid.png").write_bytes(b"not an image")
        labels, crops = self.root / "labels.csv", self.root / "images"

        def detect(image):
            color = image.getpixel((0, 0))[0]
            if color == 120:
                return []
            shoe = (0, (-3, 3, 12, 15))
            return [shoe, (1, (2, 5, 4, 7))] if color == 180 else [shoe]

        export_labels(self.originals, crops, labels, detect)
        rows = {row["sample_key"]: row for row in load_labels(labels)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(len(list(crops.glob("*.jpg"))), 3)
        self.assertEqual(rows["clear.png"]["geometry_score"], "0.25")
        self.assertNotEqual(rows["same.jpg"]["filename"], rows["same.png"]["filename"])
        self.assertEqual(rows["miss.png"]["reason"], "shoe_not_detected")
        self.assertEqual(rows["invalid.png"]["reason"], "image_unreadable")
        self.assertEqual(rows["same.jpg"]["status"], "Needs_Manual_Label")
        self.assertIsNone(label_value(rows["same.jpg"], "remain_ratio"))
        self.assertEqual(label_value({"remain_ratio": "0.0"}, "remain_ratio"), 0.0)

    def test_sampling_keeps_image_and_label_together(self):
        csv_path = self.root / "labels.csv"
        rows = []
        for index, (color, target) in enumerate(((30, 0.21), (230, 0.78), (90, -1))):
            filename = f"{index}.png"
            Image.new("RGB", (7, 7), (color,) * 3).save(self.originals / filename)
            rows.append({"filename": filename, "ratio_fusion": target,
                         "status": "Auto_Calculated" if index == 0 else "Needs_Manual_Label"})
        write_rows(csv_path, rows[::-1])
        dataset = AblationDataset(csv_path, hard_sample_ratio=1.0, images=self.originals)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.omitted["missing_label"], 1)
        for img, target in dataset:
            self.assertEqual(img.getpixel((0, 0)), (230, 230, 230))
            self.assertAlmostEqual(target.item(), 0.78)
        with self.assertRaisesRegex(ValueError, "ratio_ledger"):
            AblationDataset(csv_path, "ledger_only", images=self.originals)

    def test_training_occlusion_arms_keep_the_same_labels_and_area(self):
        name = "mask.png"
        path = self.originals / name
        Image.new("RGB", (40, 20), (22, 22, 22)).save(path)
        row = {"sample_key": name, "filename": name, "ratio_fusion": "0.25",
               "roi_xyxy": "[0, 0, 40, 20]", "mark_center_xy": "[10, 10]", "split": "train"}
        datasets = [AblationDataset(None, rows=[row], images=self.originals, occlusion=mode, mask_size=(6, 4))
                    for mode in ("mark", "control")]
        (marked, mark_target), (control, control_target) = [dataset[0] for dataset in datasets]
        self.assertEqual(mark_target, control_target)
        self.assertEqual([dataset.masked_draws for dataset in datasets], [1, 1])
        self.assertEqual(marked.getpixel((10, 10)), (96, 96, 96))
        self.assertEqual(control.getpixel((10, 10)), (22, 22, 22))
        self.assertEqual(marked.tobytes().count(bytes((96, 96, 96))), 24)
        self.assertEqual(control.tobytes().count(bytes((96, 96, 96))), 24)

    def test_group_split_and_site_holdout(self):
        labels = [{"sample_key": f"{vehicle}-{frame}", "vehicle_id": vehicle,
                   "site_id": ("test" if frame == 1 and vehicle == "A" else "train")}
                  for vehicle in "ABCD" for frame in range(2)]
        manifest = build_manifest(labels, holdout_site="test")
        self.assertEqual({row["sample_key"] for row in manifest if row["split"] == "test"}, {"A-0", "A-1"})
        by_key = lambda rows: {r["sample_key"]: r["split"] for r in rows}
        self.assertEqual(by_key(build_manifest(labels)), by_key(build_manifest(labels[::-1])))
        path = self.root / "split.csv"
        write_rows(path, manifest)
        self.assertEqual(len(partition(labels[::-1], path)["test"]), 2)
        manifest[1]["split"] = "train"
        write_rows(path, manifest)
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            partition(labels, path)
        empty_test = build_manifest(labels)
        for row in empty_test:
            if row["split"] == "test":
                row["split"] = "train"
        write_rows(path, empty_test)
        with self.assertRaisesRegex(ValueError, "test split is empty"):
            partition(labels, path)

    def test_paired_errors_use_originals_and_keep_all_rows(self):
        rows = []
        for index in range(4):
            name = f"{index}.png"
            if index != 3:
                Image.new("RGB", (20, 14), (index * 100,) * 3).save(self.originals / name)
            rows.append({"sample_key": name, "group": "vehicle:A", "target": (0.25, 0.5, None, 0.1)[index]})

        def detect(image):
            color = image.getpixel((0, 0))[0]
            shoe = (0, (0, 0, 10, 10))
            return {0: [shoe, (1, (1, 4, 3, 6))], 100: [shoe], 200: []}[color]

        def roi_predict(image):
            self.assertEqual(image.size, (10, 10))
            return 0.3

        def full_predict(image):
            self.assertEqual(image.size, (20, 14))
            return 0.4

        records, summary = evaluate_images(rows, self.originals, detect, roi_predict, full_predict)
        self.assertEqual(len(records), 4)
        self.assertEqual(summary["methods"]["geometry"]["coverage"], 0.25)
        self.assertEqual(summary["methods"]["roi"]["coverage"], 0.5)
        self.assertEqual(summary["methods"]["full"]["coverage"], 0.75)
        self.assertEqual(summary["paired"]["roi+full"]["count"], 2)
        self.assertAlmostEqual(summary["paired"]["roi+full"]["mae"]["roi"], 0.125)
        self.assertAlmostEqual(summary["paired"]["roi+full"]["mae"]["full"], 0.125)
        self.assertEqual(summary["paired"]["geometry+roi+full"]["count"], 1)
        self.assertEqual(records[1]["geometry_reason"], "mark_missing")
        self.assertEqual(records[2]["roi_reason"], "shoe_not_detected")
        self.assertEqual(records[2]["target_reason"], "missing_reference_label")
        self.assertEqual(records[3]["full_reason"], "image_unreadable")

    def test_paired_occlusion_uses_same_roi_and_equal_area(self):
        image = Image.new("RGB", (40, 20), (20, 20, 20))
        image.paste((200, 200, 200), (7, 8, 13, 12))
        image.save(self.originals / "test.png")
        row = {"sample_key": "test.png", "group": "vehicle:A",
               "roi_xyxy": "[0, 0, 40, 20]", "mark_center_xy": "[10, 10]"}
        inputs = []

        def predict(image):
            inputs.append(image)
            return {0: 0.5, 1: 0.2, 2: 0.45}[(len(inputs) - 1) % 3]

        records, summary = run_pairs([row, {**row, "sample_key": "failed.png", "mark_center_xy": ""}],
                                     self.originals, predict, (6, 4), 42)
        self.assertEqual([frame.size for frame in inputs], [image.size] * 3)
        self.assertEqual([frame.tobytes().count(bytes((96, 96, 96))) for frame in inputs], [0, 24, 24])
        self.assertEqual(records[1]["reason"], "missing_mark_center")
        self.assertAlmostEqual(summary["mean_group_absolute_delta_gap"], 0.25)
        self.assertEqual(summary["paired"], 1)
        self.assertAlmostEqual(records[0]["mark_delta"], -0.3)
        self.assertAlmostEqual(records[0]["control_delta"], -0.05)

    def test_checkpoint_errors_are_explicit(self):
        checkpoint = self.root / "weights.pth"
        with self.assertRaisesRegex(FileNotFoundError, "Missing ViT checkpoint"):
            load_vit_checkpoint(checkpoint)
        checkpoint.write_bytes(b"not a checkpoint")
        with self.assertRaisesRegex(ValueError, "Unable to load ViT checkpoint"):
            load_vit_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
