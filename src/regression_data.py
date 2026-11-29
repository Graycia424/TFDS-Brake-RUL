"""Read images and targets from the same sample record, including after resampling."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.sample_manifest import label_value


@dataclass(frozen=True)
class LabeledImage:
    sample_key: str
    path: Path
    target: float
    hard: bool


def labeled_images(rows, target_column, image_path, label_source=None):
    samples, omitted = [], Counter()
    for row in rows:
        if label_source and row.get("label_source") != label_source:
            omitted["other_label_source"] += 1
            continue
        target = label_value(row, target_column)
        if target is None:
            omitted["missing_label"] += 1
            continue
        path = image_path(row)
        if path is None or not path.is_file():
            omitted["missing_image"] += 1
            continue
        hard = row.get("status") == "Needs_Manual_Label" or row.get("Needs_Manual_Label", "").lower() in (
            "true", "1", "yes",
        )
        samples.append(LabeledImage(row["sample_key"], path, target, hard))
    return samples, omitted


class RegressionDataset(Dataset):
    def __init__(self, samples, transform=None, prepare=None):
        self.samples = samples
        self.transform = transform
        self.prepare = prepare

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        try:
            with Image.open(sample.path) as opened:
                image = opened.convert("RGB")
        except OSError as exc:
            raise ValueError(f"{sample.sample_key}: cannot read {sample.path}") from exc
        if self.prepare is not None:
            image = self.prepare(image, sample)
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(sample.target, dtype=torch.float32)
