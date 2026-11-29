"""Map ROI label rows back to full-image filenames for legacy consumers."""

import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.path_config import FULL_LABELS_CSV, TRAIN_IMAGES_DIR, VIT_LABELS_CSV
from src.sample_manifest import load_labels, source_image


def main():
    try:
        rows = load_labels(VIT_LABELS_CSV)
        if not rows:
            raise ValueError("No ROI labels to map")
        original_rows = []
        for row in rows:
            original = source_image(row, TRAIN_IMAGES_DIR)
            if original.is_file():
                original_rows.append({**row, "filename": original.name, "source_filename": original.name})
        FULL_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
        with FULL_LABELS_CSV.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=tuple(dict.fromkeys([*rows[0], "source_filename"])))
            writer.writeheader()
            writer.writerows(original_rows)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Mapped {len(original_rows)}/{len(rows)} labels; {len(rows) - len(original_rows)} original images missing.")


if __name__ == "__main__":
    main()
