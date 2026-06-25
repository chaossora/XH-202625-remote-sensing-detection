# Group Threshold Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a post-processing CLI that searches separate confidence thresholds for `ship`, `aircraft`, and `vehicle` using existing YOLO prediction files.

**Architecture:** Keep `src/evaluate.py` as the source of truth for competition matching, and add a small helper for per-group confidence filtering. Put grid enumeration, ranking, CSV/JSON writing, and CLI behavior in a new focused script `src/search_group_thresholds.py`. Tests cover the helper behavior, ranking behavior, and a tiny end-to-end search on synthetic files.

**Tech Stack:** Python 3, pytest, PyYAML, Pillow, existing YOLO text prediction format.

---

## File Structure

- Modify `src/evaluate.py`: add `filter_predictions_by_group_thresholds` and `evaluate_image_with_group_thresholds`.
- Modify `tests/test_evaluate.py`: add a focused test proving thresholds apply by prediction group.
- Create `src/search_group_thresholds.py`: threshold grids, ranking, split evaluation, output writing, and CLI.
- Create `tests/test_search_group_thresholds.py`: unit tests for grid enumeration, ranking, and synthetic output files.
- Modify `README.md`: document the new command and output files.

## Task 1: Per-Group Evaluation Helper

**Files:**
- Modify: `tests/test_evaluate.py`
- Modify: `src/evaluate.py`

- [ ] **Step 1: Write the failing helper test**

In `tests/test_evaluate.py`, update the import:

```python
from src.evaluate import (
    Counts,
    evaluate_image,
    evaluate_image_with_group_thresholds,
    evaluate_predictions,
    summarize_counts,
)
```

Add this test after `test_evaluate_image_filters_predictions_below_min_confidence`:

```python
def test_evaluate_image_filters_predictions_by_group_threshold():
    gt = [
        Detection(0, 0.25, 0.5, 0.2, 0.2),
        Detection(24, 0.75, 0.5, 0.2, 0.2),
    ]
    preds = [
        Detection(0, 0.25, 0.5, 0.2, 0.2, 0.40),
        Detection(24, 0.75, 0.5, 0.2, 0.2, 0.20),
        Detection(4, 0.50, 0.5, 0.2, 0.2, 0.70),
    ]

    counts = evaluate_image_with_group_thresholds(
        gt,
        preds,
        width=100,
        height=100,
        group_thresholds={"ship": 0.50, "aircraft": 0.60, "vehicle": 0.10},
    )

    assert counts["overall"].tp == 1
    assert counts["overall"].fp == 1
    assert counts["overall"].fn == 1
    assert counts["ship"].fn == 1
    assert counts["aircraft"].fp == 1
    assert counts["vehicle"].tp == 1
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```powershell
python -m pytest tests/test_evaluate.py::test_evaluate_image_filters_predictions_by_group_threshold -q
```

Expected: FAIL with an import error because `evaluate_image_with_group_thresholds` does not exist yet.

- [ ] **Step 3: Add the helper implementation**

In `src/evaluate.py`, add these functions after `evaluate_image`:

```python
def filter_predictions_by_group_thresholds(
    predictions: list[Detection],
    group_thresholds: dict[str, float],
) -> list[Detection]:
    return [
        prediction
        for prediction in predictions
        if prediction.confidence >= group_thresholds.get(class_group(prediction.cls), 0.0)
    ]


def evaluate_image_with_group_thresholds(
    ground_truth: list[Detection],
    predictions: list[Detection],
    width: int,
    height: int,
    group_thresholds: dict[str, float],
) -> dict[str, Counts]:
    return evaluate_image(
        ground_truth,
        filter_predictions_by_group_thresholds(predictions, group_thresholds),
        width=width,
        height=height,
        min_confidence=0.0,
    )
```

- [ ] **Step 4: Run focused evaluation tests**

Run:

```powershell
python -m pytest tests/test_evaluate.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit helper work**

Run:

```powershell
git add tests/test_evaluate.py src/evaluate.py
git commit -m "feat: add group threshold evaluation helper"
```

## Task 2: Search Script Pure Functions

**Files:**
- Create: `tests/test_search_group_thresholds.py`
- Create: `src/search_group_thresholds.py`

- [ ] **Step 1: Write failing tests for grid and ranking**

Create `tests/test_search_group_thresholds.py` with:

```python
from pathlib import Path

from PIL import Image

from src.search_group_thresholds import (
    flatten_summary,
    rank_rows,
    search_group_thresholds,
    threshold_combinations,
)


def test_threshold_combinations_returns_cartesian_product():
    combos = threshold_combinations(
        ship_thresholds=[0.1, 0.2],
        aircraft_thresholds=[0.3],
        vehicle_thresholds=[0.001, 0.01],
    )

    assert combos == [
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.01},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.01},
    ]


def test_rank_rows_prefers_low_fdr_above_recall_floor():
    rows = [
        {"overall_recall": 0.95, "overall_fdr": 0.40},
        {"overall_recall": 0.89, "overall_fdr": 0.05},
        {"overall_recall": 0.91, "overall_fdr": 0.20},
    ]

    ranked = rank_rows(rows, minimum_recall=0.90)

    assert ranked[0]["overall_recall"] == 0.91
    assert ranked[0]["overall_fdr"] == 0.20
    assert ranked[1]["overall_recall"] == 0.95
    assert ranked[2]["overall_recall"] == 0.89
```

- [ ] **Step 2: Run the focused tests and confirm they fail**

Run:

```powershell
python -m pytest tests/test_search_group_thresholds.py::test_threshold_combinations_returns_cartesian_product tests/test_search_group_thresholds.py::test_rank_rows_prefers_low_fdr_above_recall_floor -q
```

Expected: FAIL because `src/search_group_thresholds.py` does not exist.

- [ ] **Step 3: Add script constants and pure functions**

Create `src/search_group_thresholds.py` with:

```python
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
```

- [ ] **Step 4: Run the focused tests**

Run:

```powershell
python -m pytest tests/test_search_group_thresholds.py::test_threshold_combinations_returns_cartesian_product tests/test_search_group_thresholds.py::test_rank_rows_prefers_low_fdr_above_recall_floor -q
```

Expected: PASS.

- [ ] **Step 5: Commit pure function work**

Run:

```powershell
git add tests/test_search_group_thresholds.py src/search_group_thresholds.py
git commit -m "feat: add group threshold search ranking"
```

## Task 3: Split Evaluation, Outputs, And CLI

**Files:**
- Modify: `tests/test_search_group_thresholds.py`
- Modify: `src/search_group_thresholds.py`

- [ ] **Step 1: Add a failing synthetic search test**

Append these helpers and test to `tests/test_search_group_thresholds.py`:

```python
def _write_config(config_path: Path) -> None:
    config_path.write_text(
        "\n".join(
            [
                "zip_path: 数据集.zip",
                "data_dir: data",
                "outputs_dir: outputs",
                "seed: 7",
                "train_limit: 8",
                "val_limit: 4",
                "val_ratio: 0.2",
                "model: yolov8n.pt",
                "imgsz: 640",
                "epochs: 1",
                "batch: 2",
                "device: cpu",
                "conf: 0.25",
                "visualize_limit: 3",
                "split_strategy: stratified_groups",
                "required_val_groups: [ship, aircraft, vehicle]",
                "min_val_instances_per_group: 1",
                "min_train_instances_per_group: 1",
                "thresholds: [0.001, 0.01, 0.1]",
                "class_groups:",
                "  ship: [0, 1]",
                "  aircraft: [2]",
                "  vehicle: [24]",
            ]
        ),
        encoding="utf-8",
    )


def test_search_group_thresholds_writes_ranked_outputs(tmp_path: Path):
    data_dir = tmp_path / "data"
    outputs_dir = tmp_path / "outputs"
    image_dir = data_dir / "images" / "train"
    label_dir = data_dir / "labels" / "train"
    prediction_dir = outputs_dir / "predictions"
    split_dir = outputs_dir / "splits"
    config_dir = tmp_path / "configs"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    config_dir.mkdir()

    ship_image = image_dir / "ship.jpg"
    vehicle_image = image_dir / "vehicle.jpg"
    Image.new("RGB", (100, 100), "white").save(ship_image)
    Image.new("RGB", (100, 100), "white").save(vehicle_image)
    (label_dir / "ship.txt").write_text("0 0.25 0.5 0.2 0.2\n", encoding="utf-8")
    (label_dir / "vehicle.txt").write_text("24 0.75 0.5 0.2 0.2\n", encoding="utf-8")
    (prediction_dir / "ship.txt").write_text("0 0.25 0.5 0.2 0.2 0.6\n", encoding="utf-8")
    (prediction_dir / "vehicle.txt").write_text("24 0.75 0.5 0.2 0.2 0.2\n", encoding="utf-8")
    (split_dir / "val.txt").write_text(
        "\n".join([ship_image.resolve().as_posix(), vehicle_image.resolve().as_posix()]) + "\n",
        encoding="utf-8",
    )
    config_path = config_dir / "demo.yaml"
    _write_config(config_path)

    rows = search_group_thresholds(
        config_path,
        ship_thresholds=[0.5],
        aircraft_thresholds=[0.5],
        vehicle_thresholds=[0.1, 0.5],
    )

    assert len(rows) == 2
    assert rows[0]["vehicle_threshold"] == 0.1
    assert rows[0]["overall_tp"] == 2
    assert rows[0]["overall_recall"] == 1.0
    assert rows[1]["vehicle_threshold"] == 0.5
    assert rows[1]["overall_tp"] == 1
    assert rows[1]["overall_fn"] == 1
    assert (outputs_dir / "metrics" / "group_threshold_search.json").exists()
    assert (outputs_dir / "metrics" / "group_threshold_search.csv").exists()
```

- [ ] **Step 2: Run the synthetic test and confirm it fails**

Run:

```powershell
python -m pytest tests/test_search_group_thresholds.py::test_search_group_thresholds_writes_ranked_outputs -q
```

Expected: FAIL because `search_group_thresholds` does not yet evaluate splits or write outputs.

- [ ] **Step 3: Add split evaluation and output functions**

Append this code to `src/search_group_thresholds.py`:

```python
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
```

- [ ] **Step 4: Add CLI entry point**

Append this code to `src/search_group_thresholds.py`:

```python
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
```

- [ ] **Step 5: Run group-threshold tests**

Run:

```powershell
python -m pytest tests/test_search_group_thresholds.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit search script work**

Run:

```powershell
git add tests/test_search_group_thresholds.py src/search_group_thresholds.py
git commit -m "feat: search per-group thresholds"
```

## Task 4: Documentation And Real Baseline Verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README command list**

In the Quick Start command block in `README.md`, add:

```powershell
python src/search_group_thresholds.py --config configs/demo.yaml
```

After the existing "阈值搜索" section, add:

```markdown
## 分组阈值搜索

`src/search_group_thresholds.py` 会复用当前 `outputs/predictions/`，分别枚举 `ship`、`aircraft`、`vehicle` 的置信度阈值组合，并输出 `outputs/metrics/group_threshold_search.csv/json`。这个步骤不重新训练、不重新推理，适合在 baseline 训练后快速寻找更好的 Recall/FDR 折中。
```

In the output list, add:

```markdown
- `outputs/metrics/group_threshold_search.json` 和 `outputs/metrics/group_threshold_search.csv`: 分组置信度阈值组合搜索结果。
```

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Run real baseline group threshold search**

Run:

```powershell
python src/search_group_thresholds.py --config configs/baseline.yaml
```

Expected: command exits 0 and prints ranked rows.

- [ ] **Step 4: Verify output row counts**

Run:

```powershell
python -c "import csv,json; rows=json.load(open('outputs/metrics/group_threshold_search.json', encoding='utf-8')); csv_rows=list(csv.DictReader(open('outputs/metrics/group_threshold_search.csv', encoding='utf-8'))); print(len(rows), len(csv_rows), rows[0])"
```

Expected: prints `180 180` followed by the top-ranked row, and the top row contains `overall_recall >= 0.90`.

- [ ] **Step 5: Commit docs work**

Run:

```powershell
git add README.md
git commit -m "docs: document group threshold search"
```

If README already changed before the full verification, include it in the final feature commit instead of creating a duplicate docs commit.

## Task 5: Final Verification

**Files:**
- No source edits expected.

- [ ] **Step 1: Run final unit tests**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 2: Check generated outputs**

Run:

```powershell
python -c "import json,pathlib; rows=json.load(open('outputs/metrics/group_threshold_search.json', encoding='utf-8')); print('rows', len(rows)); print('top', rows[0]); print('csv_exists', pathlib.Path('outputs/metrics/group_threshold_search.csv').exists())"
```

Expected: `rows 180`, `csv_exists True`, and the top row contains threshold columns plus overall and per-group metric columns.

- [ ] **Step 3: Check git status**

Run:

```powershell
git status --short
```

Expected: no tracked source or docs changes remain unstaged or uncommitted. Ignored output files can remain on disk.

## Self-Review

- Spec coverage: Task 1 implements group-specific prediction filtering while preserving existing matching. Tasks 2 and 3 implement grid enumeration, ranked JSON/CSV output, CLI overrides, and synthetic tests. Task 4 documents the command and verifies the real 180-row baseline output. Task 5 completes final verification.
- Red-flag scan: every code change step includes exact code or exact commands; no unresolved gaps remain.
- Type consistency: threshold dictionaries use `ship`, `aircraft`, and `vehicle`; row fields use `overall_recall` and `overall_fdr`; CSV field names match the spec output contract.
