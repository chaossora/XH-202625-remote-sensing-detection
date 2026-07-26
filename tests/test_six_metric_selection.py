from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from xh_detect.cli import app
from xh_detect.evaluator import EvaluationReport, Metrics, report_to_dict
from xh_detect.six_metric_selection import (
    select_six_metric_candidate,
    write_six_metric_selection,
)


def _report(
    *,
    aircraft: Metrics,
    ship: Metrics,
    vehicle: Metrics,
    overall: Metrics | None = None,
) -> EvaluationReport:
    return EvaluationReport(
        overall_class_agnostic=overall or Metrics(270, 30, 30),
        by_coarse_class={
            "aircraft": aircraft,
            "ship": ship,
            "vehicle": vehicle,
        },
        by_fine_class={},
        by_image={},
    )


def _baseline() -> EvaluationReport:
    return _report(
        aircraft=Metrics(90, 10, 10),
        ship=Metrics(90, 10, 10),
        vehicle=Metrics(90, 10, 10),
    )


def test_selector_uses_all_six_competition_metrics() -> None:
    baseline = _baseline()
    winner = _report(
        aircraft=Metrics(91, 9, 9),
        ship=Metrics(91, 9, 9),
        vehicle=Metrics(91, 9, 9),
        overall=Metrics(273, 27, 27),
    )

    selection = select_six_metric_candidate(
        {"b90": baseline, "combined": winner},
        baseline="b90",
    )

    assert selection.winner == "combined"
    combined = next(row for row in selection.rows if row["name"] == "combined")
    assert combined["rank_sum"] == 6
    assert combined["wins_vs_baseline"] == 6
    assert combined["losses_vs_baseline"] == 0
    assert combined["pareto_dominated"] is False


def test_selector_keeps_baseline_when_candidate_is_dominated() -> None:
    baseline = _baseline()
    regressed = _report(
        aircraft=Metrics(89, 11, 11),
        ship=Metrics(89, 11, 11),
        vehicle=Metrics(89, 11, 11),
        overall=Metrics(267, 33, 33),
    )

    selection = select_six_metric_candidate(
        {"b90": baseline, "regressed": regressed},
        baseline="b90",
    )

    assert selection.winner == "b90"
    row = next(item for item in selection.rows if item["name"] == "regressed")
    assert row["pareto_dominated"] is True
    assert row["losses_vs_baseline"] == 6


def test_selector_rejects_candidates_when_all_fail_hard_gates() -> None:
    failed = _report(
        aircraft=Metrics(80, 20, 20),
        ship=Metrics(80, 20, 20),
        vehicle=Metrics(80, 20, 20),
        overall=Metrics(240, 80, 60),
    )

    try:
        select_six_metric_candidate({"b90": failed}, baseline="b90")
    except ValueError as exc:
        assert "hard gates" in str(exc)
    else:
        raise AssertionError("expected hard-gate failure")


def test_selection_writer_and_cli(tmp_path: Path) -> None:
    baseline = _baseline()
    candidate = _report(
        aircraft=Metrics(91, 9, 9),
        ship=Metrics(91, 9, 9),
        vehicle=Metrics(91, 9, 9),
        overall=Metrics(273, 27, 27),
    )
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    baseline_path = tmp_path / "b90.json"
    baseline_path.write_text(json.dumps(report_to_dict(baseline)), encoding="utf-8")
    (reports_dir / "combined-e04-a040-1024.json").write_text(
        json.dumps(report_to_dict(candidate)),
        encoding="utf-8",
    )
    output_path = tmp_path / "selection.json"

    result = CliRunner().invoke(
        app,
        [
            "select-six-metric-checkpoint",
            "--reports-dir",
            str(reports_dir),
            "--baseline-report",
            str(baseline_path),
            "--output-path",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["winner"] == "combined-e04-a040"
    assert payload["baseline"] == "b90"

    direct_path = tmp_path / "direct-selection.json"
    selection = select_six_metric_candidate(
        {"b90": baseline, "combined": candidate},
        baseline="b90",
    )
    assert write_six_metric_selection(selection, direct_path) == direct_path
    assert json.loads(direct_path.read_text(encoding="utf-8"))["winner"] == "combined"
