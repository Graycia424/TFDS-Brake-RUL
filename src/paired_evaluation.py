"""Evaluate all samples, retaining method failures and aligning errors by sample key."""

from itertools import combinations
from math import isfinite
from statistics import mean


def evaluate(rows, methods):
    if not rows:
        raise ValueError("Test split is empty")
    records = []
    for row in rows:
        target = row["target"]
        record = {"sample_key": row["sample_key"], "group": row["group"], "target": target,
                  "target_reason": "" if target is not None else "missing_reference_label"}
        for name, predict in methods.items():
            value, reason = predict(row)
            if value is not None and not isfinite(value):
                value, reason = None, "nonfinite_prediction"
            record[name] = value
            record[f"{name}_reason"] = reason if value is None else ""
            record[f"{name}_ae"] = abs(value - target) if target is not None and value is not None else None
        records.append(record)

    total = len(records)
    summary = {"total": total, "reference_labeled": sum(row["target"] is not None for row in records),
               "methods": {}, "paired": {}}
    for name in methods:
        count = sum(row[name] is not None for row in records)
        errors = [row[f"{name}_ae"] for row in records if row[f"{name}_ae"] is not None]
        summary["methods"][name] = {"predicted": count, "coverage": count / total,
                                    "error_count": len(errors), "mae": mean(errors) if errors else None}
    comparisons = list(combinations(methods, 2))
    if len(methods) > 2:
        comparisons.append(tuple(methods))
    for names in comparisons:
        common = [row for row in records if all(row[f"{name}_ae"] is not None for name in names)]
        summary["paired"]["+".join(names)] = {
            "count": len(common),
            "mae": {name: mean(row[f"{name}_ae"] for row in common) if common else None for name in names},
        }
    return records, summary
