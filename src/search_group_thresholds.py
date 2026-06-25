from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DemoConfig, ensure_dir, load_config
from src.evaluate import (
    evaluate_image_with_group_thresholds,
    label_path_for_image,
    merge_counts,
    prediction_path_for_image,
    summarize_counts,
)
from src.search_thresholds import validate_thresholds
from src.yolo_io import read_yolo_file

GROUPS = ("ship", "aircraft", "vehicle")
DEFAULT_SHIP_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]
DEFAULT_AIRCRAFT_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
DEFAULT_VEHICLE_THRESHOLDS = [0.001, 0.005, 0.01, 0.05, 0.10, 0.15]
CSV_FIELDNAMES = [
    "ship_threshold",
    "aircraft_threshold",
    "vehicle_threshold",
    "overall_tp",
    "overall_fp",
    "overall_fn",
    "overall_recall",
    "overall_fdr",
    "ship_tp",
    "ship_fp",
    "ship_fn",
    "ship_recall",
    "ship_fdr",
    "aircraft_tp",
    "aircraft_fp",
    "aircraft_fn",
    "aircraft_recall",
    "aircraft_fdr",
    "vehicle_tp",
    "vehicle_fp",
    "vehicle_fn",
    "vehicle_recall",
    "vehicle_fdr",
]


def threshold_combinations(
    ship_thresholds: list[float],
    aircraft_thresholds: list[float],
    vehicle_thresholds: list[float],
) -> list[dict[str, float]]:
    return [
        {"ship": ship, "aircraft": aircraft, "vehicle": vehicle}
        for ship, aircraft, vehicle in product(ship_thresholds, aircraft_thresholds, vehicle_thresholds)
    ]


def flatten_summary(
    group_thresholds: dict[str, float],
    summary: dict[str, dict[str, float | int]],
) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "ship_threshold": group_thresholds["ship"],
        "aircraft_threshold": group_thresholds["aircraft"],
        "vehicle_threshold": group_thresholds["vehicle"],
    }
    for group in ("overall", *GROUPS):
        values = summary[group]
        row[f"{group}_tp"] = int(values["tp"])
        row[f"{group}_fp"] = int(values["fp"])
        row[f"{group}_fn"] = int(values["fn"])
        row[f"{group}_recall"] = float(values["recall"])
        row[f"{group}_fdr"] = float(values["fdr"])
    return row


def rank_rows(
    rows: list[dict[str, float | int]],
    minimum_recall: float = 0.90,
) -> list[dict[str, float | int]]:
    qualifying = [row for row in rows if float(row["overall_recall"]) >= minimum_recall]
    remaining = [row for row in rows if float(row["overall_recall"]) < minimum_recall]
    if qualifying:
        return sorted(
            qualifying,
            key=lambda row: (float(row["overall_fdr"]), -float(row["overall_recall"])),
        ) + sorted(
            remaining,
            key=lambda row: (-float(row["overall_recall"]), float(row["overall_fdr"])),
        )
    return sorted(rows, key=lambda row: (-float(row["overall_recall"]), float(row["overall_fdr"])))


def evaluate_split_with_group_thresholds(
    config: DemoConfig,
    group_thresholds: dict[str, float],
) -> dict[str, dict[str, float | int]]:
    val_list = config.outputs_dir / "splits" / "val.txt"
    if not val_list.exists():
        raise FileNotFoundError(f"Validation split not found: {val_list}")

    predictions_dir = config.outputs_dir / "predictions"
    image_counts = []
    for line in val_list.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        image_path = Path(line)
        with Image.open(image_path) as image:
            width, height = image.size
        ground_truth = read_yolo_file(label_path_for_image(image_path), has_confidence=False)
        predictions = read_yolo_file(
            prediction_path_for_image(predictions_dir, image_path),
            has_confidence=True,
        )
        image_counts.append(
            evaluate_image_with_group_thresholds(
                ground_truth,
                predictions,
                width=width,
                height=height,
                group_thresholds=group_thresholds,
            )
        )
    return summarize_counts(merge_counts(image_counts))


def write_group_threshold_outputs(
    config: DemoConfig,
    rows: list[dict[str, float | int]],
) -> None:
    metrics_dir = ensure_dir(config.outputs_dir / "metrics")
    json_path = metrics_dir / "group_threshold_search.json"
    csv_path = metrics_dir / "group_threshold_search.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def search_group_thresholds(
    config_path: str | Path,
    ship_thresholds: list[float] | None = None,
    aircraft_thresholds: list[float] | None = None,
    vehicle_thresholds: list[float] | None = None,
    minimum_recall: float = 0.90,
) -> list[dict[str, float | int]]:
    config = load_config(config_path)
    ship_values = validate_thresholds(ship_thresholds or DEFAULT_SHIP_THRESHOLDS)
    aircraft_values = validate_thresholds(aircraft_thresholds or DEFAULT_AIRCRAFT_THRESHOLDS)
    vehicle_values = validate_thresholds(vehicle_thresholds or DEFAULT_VEHICLE_THRESHOLDS)

    rows = []
    for group_thresholds in threshold_combinations(ship_values, aircraft_values, vehicle_values):
        summary = evaluate_split_with_group_thresholds(config, group_thresholds)
        rows.append(flatten_summary(group_thresholds, summary))

    ranked = rank_rows(rows, minimum_recall=minimum_recall)
    write_group_threshold_outputs(config, ranked)
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Search per-group confidence thresholds.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to YAML config.")
    parser.add_argument("--ship-thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--aircraft-thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--vehicle-thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--minimum-recall", type=float, default=0.90)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    rows = search_group_thresholds(
        args.config,
        ship_thresholds=args.ship_thresholds,
        aircraft_thresholds=args.aircraft_thresholds,
        vehicle_thresholds=args.vehicle_thresholds,
        minimum_recall=args.minimum_recall,
    )
    for row in rows[: args.top_k]:
        print(
            "ship={ship_threshold:.3f} aircraft={aircraft_threshold:.3f} "
            "vehicle={vehicle_threshold:.3f} TP={overall_tp} FP={overall_fp} FN={overall_fn} "
            "Recall={overall_recall:.4f} FDR={overall_fdr:.4f}".format(**row)
        )


if __name__ == "__main__":
    main()
