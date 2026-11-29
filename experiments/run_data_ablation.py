"""Train one label-source ablation and evaluate against a shared validation reference."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import LOGS_DIR, VIT_IMAGES_DIR, VIT_LABELS_CSV
from src.sample_manifest import load_labels, partition, roi_image


def main():
    from experiments.ablation_dataset import STRATEGIES, AblationDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="fusion")
    parser.add_argument("--ratio", type=float, help="Fraction of difficult cases in training only")
    parser.add_argument("--train-draws", type=int, help="Fixed number of training draws with --ratio")
    parser.add_argument("--target", default="actual_ratio", help="Common reference target for validation")
    parser.add_argument("--labels", type=Path, default=VIT_LABELS_CSV)
    parser.add_argument("--manifest", type=Path, default=VIT_LABELS_CSV.with_name("split_manifest.csv"))
    parser.add_argument("--images", type=Path, default=VIT_IMAGES_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=LOGS_DIR / "ablation_data")
    parser.add_argument("--occlusion", choices=("mark", "control"), help="Train with a controlled mask on clear ROIs")
    parser.add_argument("--mask-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--no-pretrained", action="store_true", help="Use offline random initialization")
    args = parser.parse_args()
    if bool(args.occlusion) != bool(args.mask_size) or (args.mask_size and min(args.mask_size) <= 0):
        parser.error("--occlusion and a positive --mask-size WIDTH HEIGHT must be supplied together")
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    import torch
    from filelock import FileLock, Timeout
    from torch.utils.data import DataLoader

    from src.model_vit import BrakeShoeLifeModel
    from src.regression_data import RegressionDataset, labeled_images
    from src.vit_inference import vit_transform
    from tools.train_vit import fit

    try:
        required = (args.target, "roi_xyxy", "mark_center_xy") if args.occlusion else (args.target,)
        rows = partition(load_labels(args.labels, required=required), args.manifest)
        train_data = AblationDataset(args.labels, args.strategy, args.ratio, rows=rows["train"],
                                     images=args.images, seed=args.seed, transform=vit_transform(training=True, erase=args.occlusion is None),
                                     occlusion=args.occlusion, mask_size=args.mask_size, train_draws=args.train_draws)
        val_samples, val_omitted = labeled_images(rows["validation"], args.target,
                                                  lambda row: roi_image(row, args.images))
        print(f"train: {train_data.eligible_count}/{len(rows['train'])} usable, "
              f"{len(train_data)} drawn, omitted={dict(train_data.omitted)}")
        print(f"validation: {len(val_samples)}/{len(rows['validation'])} usable, omitted={dict(val_omitted)}")
        if not train_data or not val_samples:
            raise ValueError("No usable training or validation pairs")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(train_data, batch_size=4, shuffle=True)
    val = DataLoader(RegressionDataset(val_samples, vit_transform()), batch_size=4)
    model = BrakeShoeLifeModel(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.strategy}_{args.ratio}_{args.seed}"
    if args.occlusion:
        name += f"_{args.occlusion}_{args.mask_size[0]}x{args.mask_size[1]}"
    checkpoint = args.output / f"{name}.pth"
    validation_rows = sorted((sample.sample_key, sample.target) for sample in val_samples)
    training_keys = sorted(sample.sample_key for sample in train_data.samples)
    metadata = {
        "strategy": args.strategy, "ratio": args.ratio, "seed": args.seed,
        "target": args.target, "labels": str(args.labels), "manifest": str(args.manifest),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(json.dumps(validation_rows).encode()).hexdigest(),
        "training_keys_sha256": hashlib.sha256(json.dumps(training_keys).encode()).hexdigest(),
        "train_eligible": train_data.eligible_count, "train_drawn": len(train_data),
        "train_hard": sum(sample.hard for sample in train_data.samples),
        "train_omitted": train_data.omitted, "validation_eligible": len(val_samples),
        "validation_total": len(rows["validation"]), "validation_omitted": val_omitted,
        "checkpoint": str(checkpoint), "epochs": args.epochs, "pretrained": not args.no_pretrained,
        "occlusion": args.occlusion, "mask_size_px": args.mask_size, "masked_draws": train_data.masked_draws,
    }
    try:
        guard = FileLock(args.output / f"{name}.lock").acquire(timeout=0)
    except Timeout:
        parser.error(f"Run {name} is already writing in {args.output}; choose a separate --output")

    summary = args.output / f"{name}.json"
    with guard:
        summary.unlink(missing_ok=True)
        best = float("inf")
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("epoch", "train_mae", "validation_mae"))

            def report(epoch, train_mae, val_mae):
                nonlocal best
                if not math.isfinite(train_mae) or not math.isfinite(val_mae):
                    raise ValueError(f"Nonfinite MAE at epoch {epoch}")
                writer.writerow((epoch, f"{train_mae:.6f}", f"{val_mae:.6f}"))
                file.flush()
                print(f"epoch {epoch}/{args.epochs}: validation MAE={val_mae:.6f}")
                if val_mae < best:
                    best = val_mae
                    torch.save(model.state_dict(), checkpoint)

            fit(model, train, val, optimizer, torch.nn.L1Loss(), device, args.epochs, report)
        metadata["best_validation_mae"] = best
        temporary = summary.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(summary)


if __name__ == "__main__":
    main()
