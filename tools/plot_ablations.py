"""Plot validation MAE from the JSON summaries produced by run_data_ablation.py."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import LOGS_DIR

DEFAULT_RESULTS = LOGS_DIR / "ablation_data"
STRATEGY_NAMES = {
    "geometry_only": "Geometry only",
    "ledger_only": "Maintenance records only",
    "fusion": "Fusion",
}


def read_runs(results, seed, *, ratio=None, sweep=False):
    runs = {}
    protocol = None
    for path in sorted(Path(results).glob(f"*_{seed}.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["seed"] != seed or run.get("occlusion"):
            continue
        requested = run["ratio"]
        if (sweep and requested is None) or (not sweep and requested != ratio):
            continue
        strategy = run["strategy"]
        key = strategy, requested
        if strategy not in STRATEGY_NAMES or key in runs:
            raise ValueError(f"{path}: unknown or duplicate strategy/ratio {key}")
        try:
            settings = tuple(run[field] for field in (
                "validation_sha256", "labels_sha256", "manifest_sha256",
                "validation_eligible", "target", "epochs", "pretrained", "train_drawn"
            ))
            if not sweep:
                settings += (run["training_keys_sha256"],)
        except KeyError as error:
            raise ValueError(f"{path}: missing {error.args[0]}; rerun the ablation to identify its validation cohort") from error
        if run["validation_eligible"] < 1 or run["train_drawn"] < 1:
            raise ValueError(f"{path}: empty training or validation sample set")
        if protocol is not None and protocol != settings:
            raise ValueError(f"{path}: samples, labels, split or training settings differ; "
                             "use a shared cohort, seed and --train-draws budget")
        protocol = settings
        if not math.isfinite(run["best_validation_mae"]) or run["best_validation_mae"] < 0:
            raise ValueError(f"{path}: invalid best validation MAE")
        runs[key] = run
    if not runs:
        raise ValueError(f"No completed runs for seed {seed} and the requested ratio in {results}. "
                         "Run experiments/run_data_ablation.py with --ratio and --output first.")
    return runs


def save_plot(fig, output):
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def plot_data_strategy_bar(results=DEFAULT_RESULTS, seed=42, ratio=0.0, output="ablation_data_strategy_en.png"):
    runs = read_runs(results, seed, ratio=ratio)
    if len(runs) < 2:
        raise ValueError(f"Need at least two label strategies with the same training ratio ({ratio})")
    import matplotlib.pyplot as plt

    selected = [runs[name, ratio] for name in STRATEGY_NAMES if (name, ratio) in runs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [f"{STRATEGY_NAMES[r['strategy']]}\n{r['train_hard']}/{r['train_drawn']} difficult draws" for r in selected]
    bars = ax.bar(labels, [r["best_validation_mae"] for r in selected], color="#307888")
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.margins(y=0.15)
    ax.set_ylabel("Best validation MAE (relative thickness)")
    mix = "natural training mix" if ratio is None else f"requested hard fraction {ratio:g}"
    ax.set_title(f"Label sources · {mix}\n"
                 f"{selected[0]['validation_eligible']} validation samples · seed {seed}")
    save_plot(fig, output)


def plot_hard_ratio_line(results=DEFAULT_RESULTS, seed=42, output="ablation_hard_samples_en.png"):
    runs = read_runs(results, seed, sweep=True)
    import matplotlib.pyplot as plt

    series = {}
    for strategy in STRATEGY_NAMES:
        points = sorted((ratio, run["best_validation_mae"]) for (name, ratio), run in runs.items()
                        if name == strategy)
        if len(points) >= 2:
            series[strategy] = points
    if not series:
        raise ValueError("Need multiple training ratios for at least one label strategy")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for strategy, points in series.items():
        xs, ys = zip(*points)
        ax.plot(xs, ys, "o-", label=STRATEGY_NAMES[strategy])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Requested difficult-sample fraction in training")
    ax.set_ylabel("Best validation MAE (relative thickness)")
    ax.set_title(f"Training sample mix · seed {seed}\n"
                 f"{next(iter(runs.values()))['validation_eligible']} validation samples")
    ax.legend()
    save_plot(fig, output)


def main(strategy_filename="ablation_data_strategy_en.png", ratio_filename="ablation_hard_samples_en.png"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio", default="0.0", help="Training fraction for the strategy chart, or natural")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--plot", choices=("strategy", "ratio", "both"), default="both")
    args = parser.parse_args()
    try:
        if args.plot in ("strategy", "both"):
            ratio = None if args.ratio == "natural" else float(args.ratio)
            plot_data_strategy_bar(args.results, args.seed, ratio, args.output_dir / strategy_filename)
        if args.plot in ("ratio", "both"):
            plot_hard_ratio_line(args.results, args.seed, args.output_dir / ratio_filename)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
