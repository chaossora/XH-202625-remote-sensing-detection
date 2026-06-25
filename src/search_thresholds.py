from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.evaluate import evaluate_split


def validate_thresholds(thresholds: list[float]) -> list[float]:
    if not thresholds:
        raise ValueError("thresholds must not be empty")
    unique = sorted({float(threshold) for threshold in thresholds})
    invalid = [threshold for threshold in unique if threshold < 0.0 or threshold > 1.0]
    if invalid:
        raise ValueError("thresholds must be between 0.0 and 1.0")
    return unique


def search_thresholds(config_path: str | Path) -> list[dict[str, float | int]]:
    config = load_config(config_path)
    thresholds = validate_thresholds(config.thresholds)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        summary = evaluate_split(config_path, min_confidence=threshold)
        overall = summary["overall"]
        rows.append({"threshold": threshold, **overall})

    metrics_dir = ensure_dir(config.outputs_dir / "metrics")
    json_path = metrics_dir / "threshold_search.json"
    csv_path = metrics_dir / "threshold_search.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["threshold", "tp", "fp", "fn", "recall", "fdr"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Search confidence thresholds for demo predictions.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    args = parser.parse_args()

    rows = search_thresholds(args.config)
    for row in rows:
        print(
            f"{row['threshold']:.6f} TP={row['tp']} FP={row['fp']} FN={row['fn']} "
            f"Recall={row['recall']:.4f} FDR={row['fdr']:.4f}"
        )


if __name__ == "__main__":
    main()
