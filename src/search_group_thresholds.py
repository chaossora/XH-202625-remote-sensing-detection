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
