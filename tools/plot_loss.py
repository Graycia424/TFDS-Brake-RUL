"""Plot the most recent Smooth L1 training log for each image input."""

import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import LOGS_DIR


def plot_training_loss(log_dir=LOGS_DIR, output="training_loss_comparison.png"):
    import matplotlib.pyplot as plt

    runs = {}
    for variant, filename in (("ROI", "train_vit_metrics.csv"), ("Full image", "train_vit_full_metrics.csv")):
        path = Path(log_dir) / filename
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            # The trainer appends epochs and restarts at 1 for each new run.
            starts = [i for i, row in enumerate(rows) if int(row["epoch"]) == 1]
            if rows:
                runs[variant] = rows[starts[-1]:] if starts else rows
    if not runs:
        raise ValueError(f"No training loss rows in {log_dir}; run tools/train_vit.py or tools/train_vit_full.py first")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for variant, rows in runs.items():
        epochs = [int(row["epoch"]) for row in rows]
        (train,) = ax.plot(epochs, [float(row["train_loss"]) for row in rows], label=f"{variant} · training")
        ax.plot(epochs, [float(row["val_loss"]) for row in rows], "--", color=train.get_color(),
                label=f"{variant} · validation")
    ax.set_title("Smooth L1 loss · latest run per input")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smooth L1 loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    try:
        plot_training_loss()
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error))
