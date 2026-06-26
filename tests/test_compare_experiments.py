import json
from pathlib import Path

from src.compare_experiments import compare_experiments


def _write_rows(path: Path, vehicle_tp: int, vehicle_fp: int, vehicle_fn: int, overall_tp: int) -> None:
    path.parent.mkdir(parents=True)
    row = {
        "ship_threshold": 0.3,
        "aircraft_threshold": 0.35,
        "vehicle_threshold": 0.15,
        "overall_tp": overall_tp,
        "overall_fp": 20,
        "overall_fn": 10,
        "overall_recall": 0.9,
        "overall_fdr": 0.1,
        "ship_tp": 1,
        "ship_fp": 2,
        "ship_fn": 3,
        "ship_recall": 0.25,
        "ship_fdr": 0.66,
        "aircraft_tp": 4,
        "aircraft_fp": 5,
        "aircraft_fn": 6,
        "aircraft_recall": 0.4,
        "aircraft_fdr": 0.55,
        "vehicle_tp": vehicle_tp,
        "vehicle_fp": vehicle_fp,
        "vehicle_fn": vehicle_fn,
        "vehicle_recall": 0.0 if vehicle_tp + vehicle_fn == 0 else vehicle_tp / (vehicle_tp + vehicle_fn),
        "vehicle_fdr": 0.0 if vehicle_tp + vehicle_fp == 0 else vehicle_fp / (vehicle_tp + vehicle_fp),
    }
    path.write_text(json.dumps([row], indent=2), encoding="utf-8")


def test_compare_experiments_writes_json_and_markdown(tmp_path: Path):
    baseline = tmp_path / "outputs" / "metrics" / "group_threshold_search.json"
    experiment = tmp_path / "outputs" / "vehicle_boost" / "metrics" / "group_threshold_search.json"
    output_dir = tmp_path / "outputs" / "vehicle_boost"
    _write_rows(baseline, vehicle_tp=1, vehicle_fp=23, vehicle_fn=5, overall_tp=100)
    _write_rows(experiment, vehicle_tp=3, vehicle_fp=30, vehicle_fn=3, overall_tp=105)

    comparison = compare_experiments(
        baseline_metrics=baseline,
        experiment_metrics=experiment,
        output_dir=output_dir,
        baseline_name="baseline",
        experiment_name="vehicle_boost",
    )

    comparison_json = output_dir / "comparison.json"
    comparison_md = output_dir / "comparison.md"
    saved = json.loads(comparison_json.read_text(encoding="utf-8"))
    markdown = comparison_md.read_text(encoding="utf-8")

    assert comparison["vehicle"]["recall_delta"] == 0.33333333333333337
    assert saved["vehicle"]["baseline_recall"] == 1 / 6
    assert saved["vehicle"]["experiment_recall"] == 3 / 6
    assert "Vehicle recall improved" in markdown
    assert "| vehicle_boost |" in markdown
