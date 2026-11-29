"""CSV sample identity and group-disjoint split shared by training and evaluation."""

import argparse
import csv
import random
from math import isfinite
from pathlib import Path

SPLITS = ("train", "validation", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def read_csv(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            if None in row:
                raise ValueError(f"{path}:{reader.line_num}: too many CSV fields")
            if any(row.values()):
                rows.append({key: (value or "").strip() for key, value in row.items()})
        return rows


def label_value(row, column):
    raw = row.get(column, "")
    if raw in ("", None, "-1", "-1.0"):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{row.get('sample_key', '?')}: invalid {column}: {raw!r}") from exc
    if value == -1:
        return None
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{row.get('sample_key', '?')}: {column} outside [0, 1]: {raw}")
    return value


def load_labels(path, required=("remain_ratio",)):
    rows = read_csv(path, required)
    keys = set()
    for row in rows:
        legacy_name = Path(row.get("filename") or row.get("img_path", "")).stem.removesuffix("_roi")
        key = row.get("sample_key") or row.get("source_filename") or legacy_name
        if not key or key in keys:
            raise ValueError(f"{path}: empty or duplicate sample key {key!r}; supply an explicit sample_key")
        row["sample_key"] = key
        keys.add(key)
    return rows


def source_image(row, directory):
    directory = Path(directory)
    if row.get("source_filename"):
        return directory / row["source_filename"]
    # Legacy exports stored only <source_stem>_roi.jpg, even for PNG inputs.
    key = Path(row["sample_key"])
    if key.suffix.lower() in IMAGE_SUFFIXES:
        return directory / key
    matches = sorted(path for path in directory.glob(f"{key.name}.*")
                     if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if len(matches) > 1:
        raise ValueError(f"{row['sample_key']}: multiple source images; supply source_filename")
    return matches[0] if matches else directory / f"{key.name}.jpg"


def roi_image(row, directory):
    if row.get("img_path"):
        return Path(row["img_path"])
    if row.get("filename") and row.get("status") != "Unavailable":
        return Path(directory) / row["filename"]
    return None


def _group(row):
    if row.get("vehicle_id"):
        return "vehicle:" + row["vehicle_id"]
    if row.get("group_id"):
        return "group:" + row["group_id"]
    return None


def build_manifest(labels, grouping=None, seed=42, holdout_site=None):
    group_rows = {}
    for row in grouping or ():
        key = row["sample_key"]
        if not key or key in group_rows:
            raise ValueError(f"Empty or duplicate grouping key: {key!r}")
        group_rows[key] = row
    unknown = group_rows.keys() - {row["sample_key"] for row in labels}
    if unknown:
        raise ValueError(f"Grouping references unknown samples: {', '.join(sorted(unknown)[:5])}")

    records = []
    for row in labels:
        meta = dict(row)
        meta.update({key: value for key, value in group_rows.get(row["sample_key"], {}).items() if value})
        group = _group(meta)
        if group is None:
            raise ValueError(f"{row['sample_key']}: provide vehicle_id or a verified group_id")
        if holdout_site and not meta.get("site_id"):
            raise ValueError(f"{row['sample_key']}: site_id required for site holdout")
        records.append({"sample_key": row["sample_key"], "group": group,
                        "site_id": meta.get("site_id", "")})

    test_groups = {row["group"] for row in records if row["site_id"] == holdout_site}
    if holdout_site and not test_groups:
        raise ValueError(f"No samples for holdout site: {holdout_site}")
    other_groups = sorted({row["group"] for row in records} - test_groups)
    if len(other_groups) < (2 if holdout_site else 3):
        raise ValueError("At least three independent groups and nonempty train/validation/test are required")
    random.Random(seed).shuffle(other_groups)
    n_holdout = max(1, round(0.2 * len(other_groups)))
    if not holdout_site:
        test_groups = set(other_groups[:n_holdout])
        other_groups = other_groups[n_holdout:]
    validation_groups = set(other_groups[:n_holdout])
    for row in records:
        group = row["group"]
        row["split"] = ("test" if group in test_groups
                        else "validation" if group in validation_groups else "train")
    return records


def partition(labels, manifest_path):
    manifest = read_csv(manifest_path, ("sample_key", "group", "split"))
    by_key = {}
    by_group = {}
    for row in manifest:
        key, group, split = row["sample_key"], row["group"], row["split"]
        if not key or key in by_key or not group or split not in SPLITS:
            raise ValueError(f"{manifest_path}: invalid or duplicate entry for {key!r}")
        if by_group.setdefault(group, split) != split:
            raise ValueError(f"{manifest_path}: group {group!r} crosses splits")
        by_key[key] = row
    by_label = {row["sample_key"]: row for row in labels}
    if by_key.keys() != by_label.keys():
        difference = sorted(by_key.keys() ^ by_label.keys())[:5]
        raise ValueError(f"{manifest_path}: sample keys do not match labels ({', '.join(difference)})")
    splits = {split: [] for split in SPLITS}
    vehicle_splits = {}
    for key, row in by_key.items():
        label = by_label[key]
        vehicle = label.get("vehicle_id")
        if vehicle and vehicle_splits.setdefault(vehicle, row["split"]) != row["split"]:
            raise ValueError(f"{manifest_path}: vehicle {vehicle!r} crosses splits")
        splits[row["split"]].append({**label, "group": row["group"], "split": row["split"]})
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"{manifest_path}: {split} split is empty")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--groups", type=Path, help="CSV: sample_key and vehicle_id or group_id, optional site_id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-site")
    args = parser.parse_args()
    try:
        labels = load_labels(args.labels, required=())
        groups = read_csv(args.groups, ("sample_key",)) if args.groups else None
        manifest = build_manifest(labels, groups, args.seed, args.holdout_site)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("sample_key", "group", "site_id", "split"))
            writer.writeheader()
            writer.writerows(manifest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for split in SPLITS:
        rows = [row for row in manifest if row["split"] == split]
        print(f"{split}: {len(rows)} samples / {len({row['group'] for row in rows})} groups")


if __name__ == "__main__":
    main()
