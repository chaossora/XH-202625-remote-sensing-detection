from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from xh_detect.competition import FDR_GATE, RECALL_GATE
from xh_detect.evaluator import EvaluationReport

GROUPS = ("aircraft", "ship", "vehicle")


@dataclass(frozen=True)
class SixMetricCandidate:
    name: str
    report: EvaluationReport


@dataclass(frozen=True)
class SixMetricSelection:
    winner: str
    baseline: str
    rows: tuple[dict[str, object], ...]


def _validate_candidates(
    candidates: Mapping[str, EvaluationReport],
    baseline: str,
) -> tuple[SixMetricCandidate, ...]:
    if not candidates:
        raise ValueError("at least one candidate report is required")
    if baseline not in candidates:
        raise ValueError(f"baseline candidate does not exist: {baseline}")

    normalized: list[SixMetricCandidate] = []
    for name, report in candidates.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("candidate names must be non-empty strings")
        missing = [group for group in GROUPS if group not in report.by_coarse_class]
        if missing:
            raise ValueError(f"candidate {name!r} is missing groups: {', '.join(missing)}")
        normalized.append(SixMetricCandidate(name.strip(), report))
    return tuple(sorted(normalized, key=lambda item: item.name))


def _rank(
    candidates: tuple[SixMetricCandidate, ...],
    candidate: SixMetricCandidate,
    group: str,
    metric: str,
) -> int:
    value = getattr(candidate.report.by_coarse_class[group], metric)
    if metric == "recall":
        return 1 + sum(
            getattr(item.report.by_coarse_class[group], metric) > value
            for item in candidates
        )
    return 1 + sum(
        getattr(item.report.by_coarse_class[group], metric) < value for item in candidates
    )


def _dominates(left: SixMetricCandidate, right: SixMetricCandidate) -> bool:
    no_worse = True
    strictly_better = False
    for group in GROUPS:
        left_metrics = left.report.by_coarse_class[group]
        right_metrics = right.report.by_coarse_class[group]
        if left_metrics.recall < right_metrics.recall or left_metrics.fdr > right_metrics.fdr:
            no_worse = False
            break
        strictly_better = strictly_better or (
            left_metrics.recall > right_metrics.recall
            or left_metrics.fdr < right_metrics.fdr
        )
    return no_worse and strictly_better


def select_six_metric_candidate(
    candidates: Mapping[str, EvaluationReport],
    *,
    baseline: str,
) -> SixMetricSelection:
    items = _validate_candidates(candidates, baseline)
    reference = candidates[baseline]
    rows: list[dict[str, object]] = []

    for candidate in items:
        metric_ranks: dict[str, int] = {}
        metrics: dict[str, dict[str, float | int]] = {}
        wins = 0
        losses = 0
        ties = 0
        for group in GROUPS:
            current = candidate.report.by_coarse_class[group]
            base = reference.by_coarse_class[group]
            metrics[group] = {
                "tp": current.tp,
                "fp": current.fp,
                "fn": current.fn,
                "recall": current.recall,
                "fdr": current.fdr,
            }
            for metric in ("recall", "fdr"):
                key = f"{group}_{metric}"
                metric_ranks[key] = _rank(items, candidate, group, metric)
                value = getattr(current, metric)
                baseline_value = getattr(base, metric)
                improved = value > baseline_value if metric == "recall" else value < baseline_value
                regressed = value < baseline_value if metric == "recall" else value > baseline_value
                wins += int(improved)
                losses += int(regressed)
                ties += int(not improved and not regressed)

        overall = candidate.report.overall_class_agnostic
        eligible = overall.recall >= RECALL_GATE and overall.fdr <= FDR_GATE
        rows.append(
            {
                "name": candidate.name,
                "eligible": eligible,
                "rank_sum": sum(metric_ranks.values()),
                "metric_ranks": metric_ranks,
                "wins_vs_baseline": wins,
                "losses_vs_baseline": losses,
                "ties_vs_baseline": ties,
                "pareto_dominated": any(
                    _dominates(other, candidate) for other in items if other.name != candidate.name
                ),
                "overall_recall": overall.recall,
                "overall_fdr": overall.fdr,
                "metrics": metrics,
            }
        )

    eligible_rows = [row for row in rows if row["eligible"]]
    if not eligible_rows:
        raise ValueError("no candidate passes the competition Recall/FDR hard gates")
    def selection_key(row: dict[str, object]) -> tuple[bool, int, int, int, str]:
        return (
            bool(row["pareto_dominated"]),
            int(row["rank_sum"]),
            int(row["losses_vs_baseline"]),
            -int(row["wins_vs_baseline"]),
            str(row["name"]),
        )

    eligible_rows.sort(key=selection_key)
    rows.sort(
        key=lambda row: (
            not bool(row["eligible"]),
            bool(row["pareto_dominated"]),
            int(row["rank_sum"]),
            int(row["losses_vs_baseline"]),
            -int(row["wins_vs_baseline"]),
            str(row["name"]),
        )
    )
    return SixMetricSelection(
        winner=str(eligible_rows[0]["name"]),
        baseline=baseline,
        rows=tuple(rows),
    )


def write_six_metric_selection(
    selection: SixMetricSelection,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "winner": selection.winner,
                "baseline": selection.baseline,
                "selection_rule": (
                    "overall gates, Pareto front, six-metric competition rank sum, "
                    "losses/wins versus baseline"
                ),
                "rows": selection.rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_path
