"""Compare ViT heads, losses and freezing policies on one grouped validation split."""

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import LOGS_DIR, VIT_IMAGES_DIR, VIT_LABELS_CSV
from src.sample_manifest import load_labels, partition, roi_image


def build_datasets(labels_path, manifest_path, images, target):
    from torchvision import transforms

    from src.regression_data import RegressionDataset, labeled_images
    from src.vit_inference import vit_transform

    splits = partition(load_labels(labels_path, required=(target,)), manifest_path)
    training_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    datasets = {}
    for split, transform in (("train", training_transform), ("validation", vit_transform())):
        samples, omitted = labeled_images(splits[split], target, lambda row: roi_image(row, images))
        groups = {row["group"] for row in splits[split]}
        print(f"{split}: {len(samples)}/{len(splits[split])} usable, "
              f"{len(groups)} manifest groups, omitted={dict(omitted)}")
        if not samples:
            raise ValueError(f"{split}: no usable image/label pairs for {target}")
        datasets[split] = RegressionDataset(samples, transform)
    return datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", choices=("linear", "relu", "sigmoid"), default="sigmoid")
    parser.add_argument("--loss", choices=("mse", "mae", "smooth_l1", "huber"), default="smooth_l1")
    parser.add_argument("--freeze", choices=("full_finetune", "shallow_freeze", "proposed"), default="proposed")
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--manifest", type=Path, default=VIT_LABELS_CSV.with_name("split_manifest.csv"))
    parser.add_argument("--images", type=Path, default=VIT_IMAGES_DIR)
    parser.add_argument("--target", default="remain_ratio")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=LOGS_DIR / "ablation_vit_grouped")
    parser.add_argument("--no-pretrained", action="store_true", help="Use offline random initialization")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    import torch
    from torch.utils.data import DataLoader

    from experiments.ablation_vit_model import ViTRegressionAblation, evaluate_oob_rate, get_loss_function

    try:
        datasets = build_datasets(args.labels, args.manifest, args.images, args.target)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(datasets["train"], batch_size=4, shuffle=True)
    validation = DataLoader(datasets["validation"], batch_size=4)
    model = ViTRegressionAblation(args.head, args.freeze, pretrained=not args.no_pretrained).to(device)
    loss_fn = get_loss_function(args.loss)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)

    args.output.mkdir(parents=True, exist_ok=True)
    name = f"vit_{args.head}_{args.loss}_{args.freeze}_{args.seed}"
    print(f"{name}: manifest={args.manifest}, target={args.target}, device={device}")
    best_mae = float("inf")
    with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "val_loss", "val_mae", "val_oob_percent"))
        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, targets in train:
                optimizer.zero_grad()
                loss = loss_fn(model(images.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss, val_mae, val_oob = 0.0, 0.0, 0.0
            with torch.inference_mode():
                for images, targets in validation:
                    targets = targets.to(device)
                    predictions = model(images.to(device))
                    val_loss += loss_fn(predictions, targets).item() * len(targets)
                    val_mae += (predictions - targets).abs().sum().item()
                    val_oob += evaluate_oob_rate(predictions) * len(targets)

            count = len(validation.dataset)
            val_loss, val_mae, val_oob = val_loss / count, val_mae / count, val_oob / count
            writer.writerow((epoch, f"{val_loss:.6f}", f"{val_mae:.6f}", f"{val_oob:.4f}"))
            file.flush()
            print(f"epoch {epoch}/{args.epochs}: validation MAE={val_mae:.6f}, "
                  f"{args.loss}={val_loss:.6f}, out-of-range={val_oob:.2f}%")
            if val_mae < best_mae:
                best_mae = val_mae
                torch.save(model.state_dict(), args.output / f"{name}.pth")


if __name__ == "__main__":
    main()
