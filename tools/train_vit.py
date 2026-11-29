"""Train the ROI or full-image ViT regressor on a fixed group-disjoint split."""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import (LOGS_DIR, TRAIN_IMAGES_DIR, VIT_FULL_BEST_PTH, VIT_IMAGES_DIR,
                                 VIT_LABELS_CSV, VIT_ROI_BEST_PTH)
from src.sample_manifest import load_labels, partition, roi_image, source_image


def fit(model, train, val, optimizer, criterion, device, epochs, on_epoch, on_start=None):
    import torch

    for epoch in range(1, epochs + 1):
        if on_start is not None:
            on_start(epoch)
        model.train()
        train_loss = 0.0
        for images, labels in train:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(images)
        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for images, labels in val:
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                val_loss += criterion(model(images), labels).item() * len(images)
        on_epoch(epoch, train_loss / len(train.dataset), val_loss / len(val.dataset))


def main(full_image=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--manifest", type=Path, default=VIT_LABELS_CSV.with_name("split_manifest.csv"))
    parser.add_argument("--images", type=Path, default=TRAIN_IMAGES_DIR if full_image else VIT_IMAGES_DIR)
    parser.add_argument("--target", default="remain_ratio")
    parser.add_argument("--label-source")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=VIT_FULL_BEST_PTH if full_image else VIT_ROI_BEST_PTH)
    parser.add_argument("--log", type=Path, default=LOGS_DIR / (
        "train_vit_full_metrics.csv" if full_image else "train_vit_metrics.csv"))
    parser.add_argument("--no-pretrained", action="store_true", help="Use offline random initialization")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    import torch
    from torch.utils.data import DataLoader

    from src.model_vit import BrakeShoeLifeModel
    from src.regression_data import RegressionDataset, labeled_images
    from src.vit_inference import vit_transform

    image_resolver = source_image if full_image else roi_image
    try:
        columns = (args.target, "label_source") if args.label_source else (args.target,)
        splits = partition(load_labels(args.labels, required=columns), args.manifest)
        sets = {}
        for split in ("train", "validation"):
            samples, omitted = labeled_images(splits[split], args.target,
                                              lambda row: image_resolver(row, args.images), args.label_source)
            print(f"{split}: {len(samples)}/{len(splits[split])} usable, omitted={dict(omitted)}")
            if not samples:
                raise ValueError(f"{split}: no usable image/label pairs for {args.target}")
            sets[split] = RegressionDataset(samples, vit_transform(training=split == "train"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(sets["train"], batch_size=args.batch_size, shuffle=True)
    val = DataLoader(sets["validation"], batch_size=args.batch_size)
    model = BrakeShoeLifeModel(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if not args.log.exists() or args.log.stat().st_size == 0:
        with args.log.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(("epoch", "train_loss", "val_loss", "lr"))

    def maybe_unfreeze(epoch):
        if epoch == 11:
            model.vit.requires_grad_(True)
            optimizer.param_groups[0]["lr"] = 1e-5

    best = float("inf")

    def report(epoch, train_loss, val_loss):
        nonlocal best
        with args.log.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow((epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                       optimizer.param_groups[0]["lr"]))
        print(f"Epoch {epoch}/{args.epochs}: train Smooth L1={train_loss:.6f}, validation={val_loss:.6f}")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), args.checkpoint)

    print(f"manifest={args.manifest} seed={args.seed} target={args.target} checkpoint={args.checkpoint}")
    fit(model, train, val, optimizer, torch.nn.SmoothL1Loss(), device, args.epochs, report, maybe_unfreeze)


if __name__ == "__main__":
    main()
