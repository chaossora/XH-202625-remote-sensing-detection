# Stratified Split And Threshold Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add group-aware validation splitting and confidence-threshold search to make the local competition evaluation loop more representative.

**Architecture:** Extend the existing CLI toolkit without changing the training, inference, or visualization contract. `prepare_data.py` owns group-aware split construction and summary counts, `evaluate.py` owns confidence filtering and reusable split evaluation, and a new `search_thresholds.py` command loops over configured thresholds and writes JSON/CSV artifacts.

**Tech Stack:** Python 3.11, PyYAML, Pillow, pytest, existing YOLO text prediction files.

---

## File Structure

- Modify `configs/demo.yaml`: add `split_strategy`, `required_val_groups`, `min_val_instances_per_group`, and `thresholds`.
- Modify `src/config.py`: extend `DemoConfig` and `load_config` for new config keys.
- Modify `src/prepare_data.py`: add group detection, group counts, and `stratified_groups` split selection.
- Modify `src/evaluate.py`: add `min_confidence` support and reusable `evaluate_split` helper.
- Create `src/search_thresholds.py`: run evaluation repeatedly at configured thresholds and write threshold search artifacts.
- Modify `tests/test_config.py`: prove new config fields load correctly.
- Modify `tests/test_prepare_data.py`: prove group detection and stratified split include vehicle when available.
- Modify `tests/test_evaluate.py`: prove confidence filtering affects TP/FP/FN.
- Create `tests/test_search_thresholds.py`: prove threshold search produces one row per threshold.
- Modify `tests/test_script_entrypoints.py`: add `search_thresholds.py --help` coverage.
- Modify `README.md`: document the updated workflow and threshold search outputs.

## Task 1: Config Surface

**Files:**
- Modify: `configs/demo.yaml`
- Modify: `src/config.py`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Write failing config test**

Add these assertions to `tests/test_config.py::test_load_config_resolves_relative_paths` by extending the temporary YAML:

```python
"split_strategy: stratified_groups",
"required_val_groups: [ship, aircraft, vehicle]",
"min_val_instances_per_group: 3",
"thresholds: [0.001, 0.01, 0.1]",
```

Then add assertions:

```python
assert config.split_strategy == "stratified_groups"
assert config.required_val_groups == ["ship", "aircraft", "vehicle"]
assert config.min_val_instances_per_group == 3
assert config.thresholds == [0.001, 0.01, 0.1]
```

- [ ] **Step 2: Run config test to verify failure**

Run:

```powershell
python -m pytest tests/test_config.py -q
```

Expected: FAIL because `DemoConfig` does not define `split_strategy`, `required_val_groups`, `min_val_instances_per_group`, or `thresholds`.

- [ ] **Step 3: Extend demo config**

Add these keys to `configs/demo.yaml`:

```yaml
split_strategy: stratified_groups
required_val_groups: [ship, aircraft, vehicle]
min_val_instances_per_group: 3
thresholds: [0.001, 0.005, 0.01, 0.05, 0.1, 0.25]
```

- [ ] **Step 4: Extend `DemoConfig`**

Modify `src/config.py` so `DemoConfig` includes:

```python
split_strategy: str
required_val_groups: list[str]
min_val_instances_per_group: int
thresholds: list[float]
```

Update `required` in `load_config` to include those keys, and return:

```python
split_strategy=str(data["split_strategy"]),
required_val_groups=[str(group) for group in data["required_val_groups"]],
min_val_instances_per_group=int(data["min_val_instances_per_group"]),
thresholds=[float(threshold) for threshold in data["thresholds"]],
```

- [ ] **Step 5: Run config test**

Run:

```powershell
python -m pytest tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit config surface**

Run:

```powershell
git add configs/demo.yaml src/config.py tests/test_config.py
git commit -m "feat: add split and threshold config"
```

Expected: commit succeeds.

## Task 2: Group-Aware Split Helpers

**Files:**
- Modify: `src/prepare_data.py`
- Modify: `tests/test_prepare_data.py`

- [ ] **Step 1: Write failing group helper tests**

Add imports in `tests/test_prepare_data.py`:

```python
from src.prepare_data import competition_group_counts, groups_for_pair
```

Add tests:

```python
def test_groups_for_pair_detects_competition_groups(tmp_path: Path):
    label = tmp_path / "mixed.txt"
    label.write_text(
        "0 0.5 0.5 0.1 0.1\n4 0.5 0.5 0.1 0.1\n24 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    pair = ImageLabelPair(Path("mixed.jpg"), label)

    assert groups_for_pair(pair) == {"ship", "aircraft", "vehicle"}


def test_competition_group_counts_counts_instances(tmp_path: Path):
    label = tmp_path / "sample.txt"
    label.write_text(
        "0 0.5 0.5 0.1 0.1\n3 0.5 0.5 0.1 0.1\n24 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    pairs = [ImageLabelPair(Path("sample.jpg"), label)]

    assert competition_group_counts(pairs) == {"ship": 2, "aircraft": 0, "vehicle": 1}
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: FAIL because `groups_for_pair` and `competition_group_counts` do not exist.

- [ ] **Step 3: Implement group helpers**

In `src/prepare_data.py`, import `class_group`:

```python
from src.yolo_io import class_group
```

Add:

```python
COMPETITION_GROUPS = ("ship", "aircraft", "vehicle")


def groups_for_pair(pair: ImageLabelPair) -> set[str]:
    groups: set[str] = set()
    for line in pair.label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        group = class_group(int(line.split()[0]))
        if group != "unknown":
            groups.add(group)
    return groups


def competition_group_counts(pairs: list[ImageLabelPair]) -> dict[str, int]:
    counts: Counter[str] = Counter({group: 0 for group in COMPETITION_GROUPS})
    for pair in pairs:
        for line in pair.label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            group = class_group(int(line.split()[0]))
            if group != "unknown":
                counts[group] += 1
    return {group: counts[group] for group in COMPETITION_GROUPS}
```

- [ ] **Step 4: Run helper tests**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit group helpers**

Run:

```powershell
git add src/prepare_data.py tests/test_prepare_data.py
git commit -m "feat: add competition group split helpers"
```

Expected: commit succeeds.

## Task 3: Stratified Split Selection And Summary

**Files:**
- Modify: `src/prepare_data.py`
- Modify: `tests/test_prepare_data.py`

- [ ] **Step 1: Write failing stratified split test**

Add this test to `tests/test_prepare_data.py`:

```python
def _pair_with_label(tmp_path: Path, stem: str, cls: int) -> ImageLabelPair:
    label = tmp_path / f"{stem}.txt"
    label.write_text(f"{cls} 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    return ImageLabelPair(Path(f"{stem}.jpg"), label)


def test_create_stratified_split_includes_required_groups(tmp_path: Path):
    pairs = [
        _pair_with_label(tmp_path, "ship_1", 0),
        _pair_with_label(tmp_path, "ship_2", 2),
        _pair_with_label(tmp_path, "aircraft_1", 4),
        _pair_with_label(tmp_path, "aircraft_2", 5),
        _pair_with_label(tmp_path, "vehicle_1", 24),
        _pair_with_label(tmp_path, "vehicle_2", 24),
        _pair_with_label(tmp_path, "aircraft_3", 6),
        _pair_with_label(tmp_path, "ship_3", 3),
    ]

    split = create_stratified_split(
        pairs,
        seed=11,
        train_limit=4,
        val_limit=3,
        required_groups=["ship", "aircraft", "vehicle"],
        min_instances_per_group=1,
    )

    assert competition_group_counts(split.val)["ship"] >= 1
    assert competition_group_counts(split.val)["aircraft"] >= 1
    assert competition_group_counts(split.val)["vehicle"] >= 1
    assert len(split.val) == 3
    assert len(split.train) == 4
```

- [ ] **Step 2: Run test to verify failure**

Run:

```powershell
python -m pytest tests/test_prepare_data.py::test_create_stratified_split_includes_required_groups -q
```

Expected: FAIL because `create_stratified_split` does not exist.

- [ ] **Step 3: Implement stratified split**

Add `create_stratified_split` to `src/prepare_data.py`:

```python
def create_stratified_split(
    pairs: list[ImageLabelPair],
    seed: int,
    train_limit: int,
    val_limit: int,
    required_groups: list[str],
    min_instances_per_group: int,
) -> Split:
    if not pairs:
        raise ValueError("Cannot split an empty dataset")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    selected: list[ImageLabelPair] = []
    selected_keys: set[Path] = set()

    def add_pair(pair: ImageLabelPair) -> None:
        if pair.image in selected_keys:
            return
        if len(selected) >= val_limit:
            return
        selected.append(pair)
        selected_keys.add(pair.image)

    for group in required_groups:
        while competition_group_counts(selected).get(group, 0) < min_instances_per_group:
            candidate = next(
                (
                    pair
                    for pair in shuffled
                    if pair.image not in selected_keys and group in groups_for_pair(pair)
                ),
                None,
            )
            if candidate is None:
                break
            add_pair(candidate)
            if len(selected) >= val_limit:
                break

    for pair in shuffled:
        if len(selected) >= val_limit:
            break
        add_pair(pair)

    if not selected:
        raise ValueError("Validation split would be empty")
    remaining = [pair for pair in shuffled if pair.image not in selected_keys]
    train = sorted(remaining[: min(train_limit, len(remaining))])
    if not train:
        raise ValueError("Training split would be empty")
    return Split(train=train, val=sorted(selected))
```

- [ ] **Step 4: Update `prepare` and CLI to use config strategy**

In `src/prepare_data.py`, add:

```python
def create_configured_split(config: DemoConfig, pairs: list[ImageLabelPair]) -> Split:
    if config.split_strategy == "stratified_groups":
        return create_stratified_split(
            pairs,
            seed=config.seed,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            required_groups=config.required_val_groups,
            min_instances_per_group=config.min_val_instances_per_group,
        )
    if config.split_strategy == "random":
        return create_split(
            pairs,
            seed=config.seed,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            val_ratio=config.val_ratio,
        )
    raise ValueError(f"Unknown split_strategy: {config.split_strategy}")
```

Use `create_configured_split(config, pairs)` in both `prepare()` and `main()`.

- [ ] **Step 5: Add group counts to summary**

Modify `write_split_outputs` summary:

```python
summary = {
    "train_images": len(split.train),
    "val_images": len(split.val),
    "train_class_counts": class_counts(split.train),
    "val_class_counts": class_counts(split.val),
    "train_group_counts": competition_group_counts(split.train),
    "val_group_counts": competition_group_counts(split.val),
}
```

- [ ] **Step 6: Run preparation tests**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: PASS.

- [ ] **Step 7: Run real preparation**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected: `outputs/splits/summary.json` has nonzero `val_group_counts.ship`, `val_group_counts.aircraft`, and `val_group_counts.vehicle`.

- [ ] **Step 8: Commit stratified split**

Run:

```powershell
git add src/prepare_data.py tests/test_prepare_data.py
git commit -m "feat: create stratified validation split"
```

Expected: commit succeeds.

## Task 4: Confidence Filtering In Evaluation

**Files:**
- Modify: `src/evaluate.py`
- Modify: `tests/test_evaluate.py`

- [ ] **Step 1: Write failing confidence filtering test**

Add this test to `tests/test_evaluate.py`:

```python
def test_evaluate_image_filters_predictions_below_min_confidence():
    gt = [Detection(24, 0.5, 0.5, 0.2, 0.2)]
    preds = [Detection(24, 0.5, 0.5, 0.2, 0.2, 0.2)]

    counts = evaluate_image(gt, preds, width=100, height=100, min_confidence=0.5)

    assert counts["overall"].tp == 0
    assert counts["overall"].fp == 0
    assert counts["overall"].fn == 1
```

- [ ] **Step 2: Run test to verify failure**

Run:

```powershell
python -m pytest tests/test_evaluate.py::test_evaluate_image_filters_predictions_below_min_confidence -q
```

Expected: FAIL because `evaluate_image` does not accept `min_confidence`.

- [ ] **Step 3: Add `min_confidence` to `evaluate_image`**

Change signature in `src/evaluate.py`:

```python
def evaluate_image(
    ground_truth: list[Detection],
    predictions: list[Detection],
    width: int,
    height: int,
    min_confidence: float = 0.0,
) -> dict[str, Counts]:
```

Change prediction loop:

```python
filtered_predictions = [pred for pred in predictions if pred.confidence >= min_confidence]
for pred in sorted(filtered_predictions, key=lambda detection: detection.confidence, reverse=True):
```

- [ ] **Step 4: Run evaluation tests**

Run:

```powershell
python -m pytest tests/test_evaluate.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit confidence filtering**

Run:

```powershell
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: filter evaluation by confidence"
```

Expected: commit succeeds.

## Task 5: Reusable Split Evaluation And CLI Override

**Files:**
- Modify: `src/evaluate.py`
- Modify: `tests/test_evaluate.py`

- [ ] **Step 1: Write failing summary helper test**

Add this test to `tests/test_evaluate.py`:

```python
def test_summarize_counts_reports_precision_style_fdr():
    summary = summarize_counts({"overall": Counts(tp=3, fp=1, fn=2)})

    assert summary["overall"]["recall"] == 0.6
    assert summary["overall"]["fdr"] == 0.25
```

This test may already pass; keep it as guard coverage for threshold search summaries.

- [ ] **Step 2: Extract `evaluate_split` helper**

In `src/evaluate.py`, create:

```python
def evaluate_split(config_path: str | Path, min_confidence: float | None = None) -> dict[str, dict[str, float | int]]:
    config = load_config(config_path)
    threshold = config.conf if min_confidence is None else min_confidence
    return _evaluate_split_from_config(config, min_confidence=threshold)
```

Move the current `evaluate_predictions` body into:

```python
def _evaluate_split_from_config(config, min_confidence: float) -> dict[str, dict[str, float | int]]:
    ...
    image_counts.append(evaluate_image(ground_truth, predictions, width=width, height=height, min_confidence=min_confidence))
    ...
```

Then keep backward compatibility:

```python
def evaluate_predictions(config_path: str | Path) -> dict[str, dict[str, float | int]]:
    return evaluate_split(config_path)
```

- [ ] **Step 3: Add CLI `--min-confidence`**

In `main()`, add:

```python
parser.add_argument("--min-confidence", type=float, default=None, help="Override configured confidence threshold.")
```

Call:

```python
summary = evaluate_split(args.config, min_confidence=args.min_confidence)
```

- [ ] **Step 4: Run tests**

Run:

```powershell
python -m pytest tests/test_evaluate.py tests/test_script_entrypoints.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit reusable evaluation**

Run:

```powershell
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: expose reusable split evaluation"
```

Expected: commit succeeds.

## Task 6: Threshold Search Command

**Files:**
- Create: `src/search_thresholds.py`
- Create: `tests/test_search_thresholds.py`
- Modify: `tests/test_script_entrypoints.py`

- [ ] **Step 1: Write failing threshold validation tests**

Create `tests/test_search_thresholds.py`:

```python
import pytest

from src.search_thresholds import validate_thresholds


def test_validate_thresholds_rejects_empty_list():
    with pytest.raises(ValueError, match="thresholds"):
        validate_thresholds([])


def test_validate_thresholds_rejects_values_outside_unit_interval():
    with pytest.raises(ValueError, match="0.0 and 1.0"):
        validate_thresholds([0.1, 1.5])


def test_validate_thresholds_sorts_unique_values():
    assert validate_thresholds([0.25, 0.001, 0.25]) == [0.001, 0.25]
```

- [ ] **Step 2: Add failing entrypoint test**

Add to `tests/test_script_entrypoints.py`:

```python
def test_search_thresholds_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/search_thresholds.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Search confidence thresholds" in result.stdout
```

- [ ] **Step 3: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_search_thresholds.py tests/test_script_entrypoints.py -q
```

Expected: FAIL because `src.search_thresholds` does not exist.

- [ ] **Step 4: Implement threshold search module**

Create `src/search_thresholds.py`:

```python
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
```

- [ ] **Step 5: Run threshold search tests**

Run:

```powershell
python -m pytest tests/test_search_thresholds.py tests/test_script_entrypoints.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit threshold search command**

Run:

```powershell
git add src/search_thresholds.py tests/test_search_thresholds.py tests/test_script_entrypoints.py
git commit -m "feat: add confidence threshold search"
```

Expected: commit succeeds.

## Task 7: End-To-End Verification And Documentation

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run all tests**

Run:

```powershell
python -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Recreate stratified split**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected: `outputs/splits/summary.json` contains nonzero `val_group_counts.ship`, `val_group_counts.aircraft`, and `val_group_counts.vehicle`.

- [ ] **Step 3: Re-run inference on the new split**

Run:

```powershell
python src/infer.py --config configs/demo.yaml
```

Expected: `outputs/predictions/` contains 80 prediction files.

- [ ] **Step 4: Run single-threshold evaluation**

Run:

```powershell
python src/evaluate.py --config configs/demo.yaml
```

Expected: `outputs/metrics/metrics.json` and `outputs/metrics/metrics.csv` exist.

- [ ] **Step 5: Run threshold search**

Run:

```powershell
python src/search_thresholds.py --config configs/demo.yaml
```

Expected: `outputs/metrics/threshold_search.json` and `outputs/metrics/threshold_search.csv` exist, with one row for each configured threshold.

- [ ] **Step 6: Update README**

Add this command to the quickstart:

```powershell
python src/search_thresholds.py --config configs/demo.yaml
```

Add a short section:

```markdown
## 阈值搜索

`src/search_thresholds.py` 会复用当前 `outputs/predictions/`，按 `configs/demo.yaml` 里的 `thresholds` 扫描置信度阈值，并输出 `outputs/metrics/threshold_search.csv/json`。推理前建议保持较低 `conf`，这样阈值搜索有足够候选框可过滤。
```

Update smoke results with the new `val_group_counts` and threshold search output filenames.

- [ ] **Step 7: Commit documentation**

Run:

```powershell
git add README.md
git commit -m "docs: document threshold search workflow"
```

Expected: commit succeeds.

