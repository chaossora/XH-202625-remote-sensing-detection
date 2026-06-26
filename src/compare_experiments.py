from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir


def load_top_row(path: Path) -> dict[str, float | int]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"No metric rows found in {path}")
    return rows[0]


def _float(row: dict[str, float | int], key: str) -> float:
    return float(row[key])


def _int(row: dict[str, float | int], key: str) -> int:
    return int(row[key])


def metric_block(
    baseline: dict[str, float | int],
    experiment: dict[str, float | int],
    group: str,
) -> dict[str, float | int]:
    baseline_recall = _float(baseline, f"{group}_recall")
    experiment_recall = _float(experiment, f"{group}_recall")
    baseline_fdr = _float(baseline, f"{group}_fdr")
    experiment_fdr = _float(experiment, f"{group}_fdr")
    return {
        "baseline_tp": _int(baseline, f"{group}_tp"),
        "baseline_fp": _int(baseline, f"{group}_fp"),
        "baseline_fn": _int(baseline, f"{group}_fn"),
        "baseline_recall": baseline_recall,
        "baseline_fdr": baseline_fdr,
        "experiment_tp": _int(experiment, f"{group}_tp"),
        "experiment_fp": _int(experiment, f"{group}_fp"),
        "experiment_fn": _int(experiment, f"{group}_fn"),
        "experiment_recall": experiment_recall,
        "experiment_fdr": experiment_fdr,
        "recall_delta": experiment_recall - baseline_recall,
        "fdr_delta": experiment_fdr - baseline_fdr,
    }


def write_markdown(
    path: Path,
    comparison: dict[str, object],
    baseline_name: str,
    experiment_name: str,
) -> None:
    vehicle = comparison["vehicle"]
    overall = comparison["overall"]
    verdict = (
        "Vehicle recall improved"
        if vehicle["recall_delta"] > 0
        else "Vehicle recall did not improve"
    )
    lines = [
        "# Vehicle Boost Experiment Comparison",
        "",
        "## Verdict",
        "",
        f"{verdict}. Vehicle recall delta: {vehicle['recall_delta']:.4f}. Vehicle FDR delta: {vehicle['fdr_delta']:.4f}.",
        "",
        "## Metrics",
        "",
        "| run | group | TP | FP | FN | Recall | FDR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| {baseline_name} | vehicle | {vehicle['baseline_tp']} | {vehicle['baseline_fp']} | {vehicle['baseline_fn']} | {vehicle['baseline_recall']:.4f} | {vehicle['baseline_fdr']:.4f} |",
        f"| {experiment_name} | vehicle | {vehicle['experiment_tp']} | {vehicle['experiment_fp']} | {vehicle['experiment_fn']} | {vehicle['experiment_recall']:.4f} | {vehicle['experiment_fdr']:.4f} |",
        f"| {baseline_name} | overall | {overall['baseline_tp']} | {overall['baseline_fp']} | {overall['baseline_fn']} | {overall['baseline_recall']:.4f} | {overall['baseline_fdr']:.4f} |",
        f"| {experiment_name} | overall | {overall['experiment_tp']} | {overall['experiment_fp']} | {overall['experiment_fn']} | {overall['experiment_recall']:.4f} | {overall['experiment_fdr']:.4f} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def compare_experiments(
    baseline_metrics: str | Path,
    experiment_metrics: str | Path,
    output_dir: str | Path,
    baseline_name: str = "baseline",
    experiment_name: str = "vehicle_boost",
) -> dict[str, object]:
    baseline = load_top_row(Path(baseline_metrics))
    experiment = load_top_row(Path(experiment_metrics))
    comparison: dict[str, object] = {
        "baseline_name": baseline_name,
        "experiment_name": experiment_name,
        "baseline_thresholds": {
            "ship": float(baseline["ship_threshold"]),
            "aircraft": float(baseline["aircraft_threshold"]),
            "vehicle": float(baseline["vehicle_threshold"]),
        },
        "experiment_thresholds": {
            "ship": float(experiment["ship_threshold"]),
            "aircraft": float(experiment["aircraft_threshold"]),
            "vehicle": float(experiment["vehicle_threshold"]),
        },
        "overall": metric_block(baseline, experiment, "overall"),
        "vehicle": metric_block(baseline, experiment, "vehicle"),
    }
    target = ensure_dir(Path(output_dir))
    (target / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(target / "comparison.md", comparison, baseline_name, experiment_name)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and vehicle boost experiment metrics.")
    parser.add_argument("--baseline", default="outputs/metrics/group_threshold_search.json")
    parser.add_argument("--experiment", default="outputs/vehicle_boost/metrics/group_threshold_search.json")
    parser.add_argument("--output-dir", default="outputs/vehicle_boost")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--experiment-name", default="vehicle_boost")
    args = parser.parse_args()

    comparison = compare_experiments(
        baseline_metrics=args.baseline,
        experiment_metrics=args.experiment,
        output_dir=args.output_dir,
        baseline_name=args.baseline_name,
        experiment_name=args.experiment_name,
    )
    vehicle = comparison["vehicle"]
    print(
        "vehicle_recall_delta={recall_delta:.4f} "
        "vehicle_fdr_delta={fdr_delta:.4f}".format(**vehicle)
    )


if __name__ == "__main__":
    main()
