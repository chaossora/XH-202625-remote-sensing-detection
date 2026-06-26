# Vehicle Boost Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and run a vehicle-focused YOLO experiment that oversamples vehicle-positive training images, evaluates the same validation split, and reports whether vehicle recall improved.

**Architecture:** Keep the existing baseline workflow intact and add an experiment path beside it. First make training and inference use an explicit config `run_name`, then add a vehicle boost split writer that creates `outputs/vehicle_boost/`, then add a comparison report over baseline and experiment metrics. The real training/evaluation run is the final task so code changes can be tested quickly before the GPU run.

**Tech Stack:** Python 3, pytest, PyYAML, Pillow, Ultralytics YOLO, existing YOLO text labels and metrics scripts.

---

## File Structure

- Modify `src/config.py`: add optional `run_name` to `DemoConfig` and `load_config`, defaulting to `demo`.
- Modify `src/train.py`: add dataset YAML resolution helper and use `config.run_name` for the Ultralytics run name.
- Modify `src/infer.py`: resolve inference weights from `runs/detect/<run_name>/weights/best.pt` before falling back to the model name.
- Modify `tests/test_config.py`: cover default and explicit `run_name`.
- Create `tests/test_train_helpers.py`: cover dataset YAML selection without importing Ultralytics.
- Modify `tests/test_infer_helpers.py`: cover run-specific weight resolution.
- Create `src/prepare_vehicle_boost.py`: write oversampled vehicle training split and dataset YAML.
- Create `tests/test_prepare_vehicle_boost.py`: cover repeat factor, validation equality, and summary output.
- Create `configs/vehicle_boost.yaml`: experiment config using `outputs/vehicle_boost`, `run_name: vehicle_boost`, `imgsz: 768`, `epochs: 30`, `batch: 8`, `device: 0`.
- Create `src/compare_experiments.py`: compare baseline and vehicle boost top threshold-search rows.
- Create `tests/test_compare_experiments.py`: cover comparison JSON/Markdown output.
- Modify `tests/test_script_entrypoints.py`: add help smoke tests for new scripts.
- Modify `README.md`: document the vehicle boost experiment commands and generated outputs.

## Task 1: Run Name And Dataset Resolution

**Files:**
- Modify: `src/config.py`
- Modify: `src/train.py`
- Modify: `src/infer.py`
- Modify: `tests/test_config.py`
- Create: `tests/test_train_helpers.py`
- Modify: `tests/test_infer_helpers.py`

- [ ] **Step 1: Write failing config tests**

Append these assertions to `test_load_config_resolves_relative_paths` in `tests/test_config.py`:

```python
    assert config.run_name == "demo"
```

Add this test after `test_load_config_resolves_relative_paths`:

```python
def test_load_config_reads_explicit_run_name(tmp_path: Path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "demo.yaml"
    config_path.write_text(
        "\n".join(
            [
                "zip_path: 数据集.zip",
                "data_dir: data",
                "outputs_dir: outputs/vehicle_boost",
                "seed: 7",
                "train_limit: 8",
                "val_limit: 4",
                "val_ratio: 0.2",
                "model: yolov8n.pt",
                "imgsz: 768",
                "epochs: 30",
                "batch: 8",
                "device: 0",
                "conf: 0.001",
                "visualize_limit: 3",
                "split_strategy: stratified_groups",
                "required_val_groups: [ship, aircraft, vehicle]",
                "min_val_instances_per_group: 3",
                "min_train_instances_per_group: 2",
                "thresholds: [0.001, 0.01, 0.1]",
                "run_name: vehicle_boost",
                "class_groups:",
                "  ship: [0, 1]",
                "  aircraft: [2]",
                "  vehicle: [24]",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.outputs_dir == tmp_path / "outputs" / "vehicle_boost"
    assert config.run_name == "vehicle_boost"
    assert config.device == "0"
```

- [ ] **Step 2: Run config tests and confirm red**

Run:

```powershell
python -m pytest tests/test_config.py::test_load_config_resolves_relative_paths tests/test_config.py::test_load_config_reads_explicit_run_name -q
```

Expected: FAIL with an `AttributeError` or dataclass constructor issue because `run_name` is not defined yet.

- [ ] **Step 3: Add `run_name` to config loading**

In `src/config.py`, add `run_name` to `DemoConfig` after `model`:

```python
    model: str
    run_name: str
    imgsz: int
```

In `load_config`, do not add `run_name` to the `required` list. In the `DemoConfig(...)` return value, add:

```python
        model=str(data["model"]),
        run_name=str(data.get("run_name", "demo")),
        imgsz=int(data["imgsz"]),
```

- [ ] **Step 4: Run config tests and confirm green**

Run:

```powershell
python -m pytest tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Write failing train helper tests**

Create `tests/test_train_helpers.py` with:

```python
from pathlib import Path

import pytest

from src.train import dataset_yaml_for_outputs


def test_dataset_yaml_for_outputs_prefers_experiment_dataset_yaml(tmp_path: Path):
    outputs_dir = tmp_path / "outputs" / "vehicle_boost"
    outputs_dir.mkdir(parents=True)
    dataset_yaml = outputs_dir / "dataset.yaml"
    legacy_yaml = outputs_dir / "dataset_demo.yaml"
    dataset_yaml.write_text("path: data\n", encoding="utf-8")
    legacy_yaml.write_text("path: legacy\n", encoding="utf-8")

    assert dataset_yaml_for_outputs(outputs_dir) == dataset_yaml


def test_dataset_yaml_for_outputs_falls_back_to_legacy_name(tmp_path: Path):
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    legacy_yaml = outputs_dir / "dataset_demo.yaml"
    legacy_yaml.write_text("path: data\n", encoding="utf-8")

    assert dataset_yaml_for_outputs(outputs_dir) == legacy_yaml


def test_dataset_yaml_for_outputs_reports_missing_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Prepared dataset YAML not found"):
        dataset_yaml_for_outputs(tmp_path / "missing")
```

- [ ] **Step 6: Run train helper tests and confirm red**

Run:

```powershell
python -m pytest tests/test_train_helpers.py -q
```

Expected: FAIL because `dataset_yaml_for_outputs` does not exist.

- [ ] **Step 7: Add dataset YAML helper and run name use**

In `src/train.py`, add this function after imports:

```python
def dataset_yaml_for_outputs(outputs_dir: Path) -> Path:
    for filename in ("dataset.yaml", "dataset_demo.yaml"):
        path = outputs_dir / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Prepared dataset YAML not found: {outputs_dir / 'dataset.yaml'} "
        f"or {outputs_dir / 'dataset_demo.yaml'}"
    )
```

Then replace:

```python
    dataset_yaml = config.outputs_dir / "dataset_demo.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {dataset_yaml}")
```

with:

```python
    dataset_yaml = dataset_yaml_for_outputs(config.outputs_dir)
```

And replace:

```python
        name="demo",
```

with:

```python
        name=config.run_name,
```

- [ ] **Step 8: Run train helper tests and confirm green**

Run:

```powershell
python -m pytest tests/test_train_helpers.py -q
```

Expected: PASS.

- [ ] **Step 9: Write failing inference run-specific test**

Update the imports in `tests/test_infer_helpers.py`:

```python
from src.config import DemoConfig
from src.infer import (
    clear_prediction_dir,
    detections_from_result,
    prediction_path_for_image,
    resolve_weights,
    weights_for_config,
)
```

Add these helpers and test:

```python
def _config_for_weights(tmp_path: Path, run_name: str = "vehicle_boost") -> DemoConfig:
    return DemoConfig(
        zip_path=tmp_path / "数据集.zip",
        data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "outputs",
        seed=7,
        train_limit=8,
        val_limit=4,
        val_ratio=0.2,
        model="fallback.pt",
        run_name=run_name,
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        conf=0.25,
        visualize_limit=3,
        split_strategy="stratified_groups",
        required_val_groups=["ship", "aircraft", "vehicle"],
        min_val_instances_per_group=1,
        min_train_instances_per_group=1,
        thresholds=[0.1],
        class_groups={"ship": [0], "aircraft": [4], "vehicle": [24]},
    )


def test_weights_for_config_uses_named_run_directory(tmp_path: Path, monkeypatch):
    boost_best = tmp_path / "runs" / "detect" / "vehicle_boost" / "weights" / "best.pt"
    boost_best.parent.mkdir(parents=True)
    boost_best.write_bytes(b"boost")
    monkeypatch.chdir(tmp_path)

    assert weights_for_config(_config_for_weights(tmp_path)) == boost_best
```

- [ ] **Step 10: Run the new inference helper test**

Run:

```powershell
python -m pytest tests/test_infer_helpers.py::test_weights_for_config_uses_named_run_directory -q
```

Expected: FAIL with an import error because `weights_for_config` does not exist yet.

- [ ] **Step 11: Use `run_name` in inference**

In `src/infer.py`, update the config import:

```python
from src.config import DemoConfig, ensure_dir, load_config
```

Add this helper after `load_image_list`:

```python
def weights_for_config(config: DemoConfig) -> Path | str:
    return resolve_weights(Path("runs") / "detect" / config.run_name, config.model)
```

Then replace this line in `run_inference`:

```python
    weights = resolve_weights(Path("runs") / "detect", config.model)
```

with:

```python
    weights = weights_for_config(config)
```

- [ ] **Step 12: Run focused tests**

Run:

```powershell
python -m pytest tests/test_config.py tests/test_train_helpers.py tests/test_infer_helpers.py -q
```

Expected: PASS.

- [ ] **Step 13: Commit run-name support**

Run:

```powershell
git add src/config.py src/train.py src/infer.py tests/test_config.py tests/test_train_helpers.py tests/test_infer_helpers.py
git commit -m "feat: support named experiment runs"
```

## Task 2: Vehicle Boost Split Writer And Config

**Files:**
- Create: `src/prepare_vehicle_boost.py`
- Create: `tests/test_prepare_vehicle_boost.py`
- Create: `configs/vehicle_boost.yaml`
- Modify: `tests/test_script_entrypoints.py`

- [ ] **Step 1: Write failing vehicle boost split test**

Create `tests/test_prepare_vehicle_boost.py` with:

```python
import json
from pathlib import Path

import yaml

from src.prepare_data import ImageLabelPair, Split
from src.prepare_vehicle_boost import (
    build_boosted_train_pairs,
    vehicle_positive_pairs,
    write_vehicle_boost_outputs,
)


def _pair(tmp_path: Path, stem: str, label_text: str) -> ImageLabelPair:
    image = tmp_path / "data" / "images" / "train" / f"{stem}.jpg"
    label = tmp_path / "data" / "labels" / "train" / f"{stem}.txt"
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"jpg")
    label.write_text(label_text, encoding="utf-8")
    return ImageLabelPair(image=image, label=label)


def test_build_boosted_train_pairs_repeats_vehicle_positive_pairs(tmp_path: Path):
    ship = _pair(tmp_path, "ship", "0 0.5 0.5 0.1 0.1\n")
    vehicle = _pair(tmp_path, "vehicle", "24 0.5 0.5 0.1 0.1\n")
    mixed = _pair(tmp_path, "mixed", "4 0.5 0.5 0.1 0.1\n24 0.4 0.4 0.1 0.1\n")

    boosted = build_boosted_train_pairs([ship, vehicle, mixed], repeat_factor=4)

    assert boosted.count(ship) == 1
    assert boosted.count(vehicle) == 4
    assert boosted.count(mixed) == 4
    assert vehicle_positive_pairs([ship, vehicle, mixed]) == [vehicle, mixed]


def test_write_vehicle_boost_outputs_preserves_validation_and_writes_summary(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "dataset.yaml").write_text("nc: 25\nnames: {0: ship, 24: vehicle}\n", encoding="utf-8")
    ship = _pair(tmp_path, "ship", "0 0.5 0.5 0.1 0.1\n")
    vehicle = _pair(tmp_path, "vehicle", "24 0.5 0.5 0.1 0.1\n")
    val_vehicle = _pair(tmp_path, "val_vehicle", "24 0.3 0.3 0.1 0.1\n")
    split = Split(train=[ship, vehicle], val=[val_vehicle])
    outputs_dir = tmp_path / "outputs" / "vehicle_boost"

    written = write_vehicle_boost_outputs(
        split=split,
        outputs_dir=outputs_dir,
        data_dir=data_dir,
        repeat_factor=3,
    )

    train_lines = (outputs_dir / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    val_lines = (outputs_dir / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
    summary = json.loads((outputs_dir / "splits" / "summary.json").read_text(encoding="utf-8"))
    dataset_yaml = yaml.safe_load((outputs_dir / "dataset.yaml").read_text(encoding="utf-8"))

    assert len(train_lines) == 4
    assert train_lines.count(vehicle.image.resolve().as_posix()) == 3
    assert val_lines == [val_vehicle.image.resolve().as_posix()]
    assert summary["repeat_factor"] == 3
    assert summary["unique_train_images"] == 2
    assert summary["vehicle_positive_unique_train_images"] == 1
    assert summary["train_lines"] == 4
    assert dataset_yaml["train"] == written["train"].resolve().as_posix()
    assert dataset_yaml["val"] == written["val"].resolve().as_posix()
```

- [ ] **Step 2: Run vehicle boost split tests and confirm red**

Run:

```powershell
python -m pytest tests/test_prepare_vehicle_boost.py -q
```

Expected: FAIL because `src.prepare_vehicle_boost` does not exist.

- [ ] **Step 3: Create vehicle boost split writer**

Create `src/prepare_vehicle_boost.py` with:

```python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.prepare_data import (
    ImageLabelPair,
    Split,
    class_counts,
    competition_group_counts,
    create_configured_split,
    discover_pairs,
    extract_zip_if_needed,
    groups_for_pair,
)


def vehicle_positive_pairs(pairs: list[ImageLabelPair]) -> list[ImageLabelPair]:
    return [pair for pair in pairs if "vehicle" in groups_for_pair(pair)]


def build_boosted_train_pairs(
    train_pairs: list[ImageLabelPair],
    repeat_factor: int,
) -> list[ImageLabelPair]:
    if repeat_factor < 1:
        raise ValueError("repeat_factor must be >= 1")
    boosted = list(train_pairs)
    vehicle_pairs = vehicle_positive_pairs(train_pairs)
    for _ in range(repeat_factor - 1):
        boosted.extend(vehicle_pairs)
    return boosted


def _write_image_list(path: Path, pairs: list[ImageLabelPair]) -> None:
    lines = [pair.image.resolve().as_posix() for pair in pairs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vehicle_boost_outputs(
    split: Split,
    outputs_dir: Path,
    data_dir: Path,
    repeat_factor: int,
) -> dict[str, Path]:
    splits_dir = ensure_dir(outputs_dir / "splits")
    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"
    boosted_train = build_boosted_train_pairs(split.train, repeat_factor=repeat_factor)
    _write_image_list(train_txt, boosted_train)
    _write_image_list(val_txt, split.val)

    source_yaml = yaml.safe_load((data_dir / "dataset.yaml").read_text(encoding="utf-8")) or {}
    dataset_yaml = outputs_dir / "dataset.yaml"
    dataset_data = {
        "path": data_dir.resolve().as_posix(),
        "train": train_txt.resolve().as_posix(),
        "val": val_txt.resolve().as_posix(),
        "nc": int(source_yaml.get("nc", len(source_yaml.get("names", {})))),
        "names": source_yaml.get("names", {}),
    }
    dataset_yaml.write_text(
        yaml.safe_dump(dataset_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    vehicle_pairs = vehicle_positive_pairs(split.train)
    summary_path = splits_dir / "summary.json"
    summary = {
        "repeat_factor": repeat_factor,
        "train_lines": len(boosted_train),
        "unique_train_images": len({pair.image for pair in split.train}),
        "vehicle_positive_unique_train_images": len({pair.image for pair in vehicle_pairs}),
        "val_images": len(split.val),
        "train_class_counts": class_counts(boosted_train),
        "val_class_counts": class_counts(split.val),
        "train_group_counts": competition_group_counts(boosted_train),
        "val_group_counts": competition_group_counts(split.val),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"train": train_txt, "val": val_txt, "dataset": dataset_yaml, "summary": summary_path}


def prepare_vehicle_boost(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    repeat_factor: int = 4,
) -> dict[str, Path]:
    config = load_config(config_path)
    target_outputs = Path(output_dir) if output_dir is not None else config.outputs_dir
    extract_zip_if_needed(config.zip_path, config.data_dir)
    pairs = discover_pairs(config.data_dir)
    split = create_configured_split(config, pairs)
    return write_vehicle_boost_outputs(
        split=split,
        outputs_dir=target_outputs,
        data_dir=config.data_dir,
        repeat_factor=repeat_factor,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare vehicle-boosted training split.")
    parser.add_argument("--config", default="configs/vehicle_boost.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--repeat-factor", type=int, default=4)
    args = parser.parse_args()

    outputs = prepare_vehicle_boost(
        args.config,
        output_dir=args.output_dir,
        repeat_factor=args.repeat_factor,
    )
    for name, path in outputs.items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run vehicle boost split tests and confirm green**

Run:

```powershell
python -m pytest tests/test_prepare_vehicle_boost.py -q
```

Expected: PASS.

- [ ] **Step 5: Add vehicle boost config**

Create `configs/vehicle_boost.yaml` with:

```yaml
zip_path: 数据集.zip
data_dir: data
outputs_dir: outputs/vehicle_boost
seed: 20260625
train_limit: 1200
val_limit: 240
val_ratio: 0.18
model: yolov8n.pt
run_name: vehicle_boost
imgsz: 768
epochs: 30
batch: 8
device: 0
conf: 0.001
visualize_limit: 24
split_strategy: stratified_groups
required_val_groups: [ship, aircraft, vehicle]
min_val_instances_per_group: 3
min_train_instances_per_group: 3
thresholds: [0.001, 0.005, 0.01, 0.05, 0.1, 0.25]
class_groups:
  ship: [0, 1, 2, 3]
  aircraft: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  vehicle: [24]
```

- [ ] **Step 6: Add config and script entrypoint tests**

Add to `tests/test_config.py`:

```python
def test_vehicle_boost_config_loads():
    config = load_config("configs/vehicle_boost.yaml")

    assert config.outputs_dir == Path("outputs/vehicle_boost").resolve()
    assert config.run_name == "vehicle_boost"
    assert config.imgsz == 768
    assert config.epochs == 30
    assert config.device == "0"
```

Add to `tests/test_script_entrypoints.py`:

```python
def test_prepare_vehicle_boost_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/prepare_vehicle_boost.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Prepare vehicle-boosted training split" in result.stdout
```

- [ ] **Step 7: Run focused tests**

Run:

```powershell
python -m pytest tests/test_config.py tests/test_prepare_vehicle_boost.py tests/test_script_entrypoints.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit vehicle boost split work**

Run:

```powershell
git add src/prepare_vehicle_boost.py tests/test_prepare_vehicle_boost.py configs/vehicle_boost.yaml tests/test_config.py tests/test_script_entrypoints.py
git commit -m "feat: prepare vehicle boost experiment split"
```

## Task 3: Experiment Comparison Report

**Files:**
- Create: `src/compare_experiments.py`
- Create: `tests/test_compare_experiments.py`
- Modify: `tests/test_script_entrypoints.py`

- [ ] **Step 1: Write failing comparison test**

Create `tests/test_compare_experiments.py` with:

```python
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
```

- [ ] **Step 2: Run comparison test and confirm red**

Run:

```powershell
python -m pytest tests/test_compare_experiments.py -q
```

Expected: FAIL because `src.compare_experiments` does not exist.

- [ ] **Step 3: Create comparison script**

Create `src/compare_experiments.py` with:

```python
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
        f"## Verdict",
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
```

- [ ] **Step 4: Run comparison test and confirm green**

Run:

```powershell
python -m pytest tests/test_compare_experiments.py -q
```

Expected: PASS.

- [ ] **Step 5: Add script entrypoint test**

Add to `tests/test_script_entrypoints.py`:

```python
def test_compare_experiments_script_entrypoint_can_show_help():
    result = subprocess.run(
        [sys.executable, "src/compare_experiments.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Compare baseline and vehicle boost experiment metrics" in result.stdout
```

- [ ] **Step 6: Run focused tests**

Run:

```powershell
python -m pytest tests/test_compare_experiments.py tests/test_script_entrypoints.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit comparison report**

Run:

```powershell
git add src/compare_experiments.py tests/test_compare_experiments.py tests/test_script_entrypoints.py
git commit -m "feat: compare vehicle boost experiment"
```

## Task 4: Documentation And Real Experiment Run

**Files:**
- Modify: `README.md`
- Ignored outputs expected under `outputs/vehicle_boost/` and `runs/detect/vehicle_boost/`

- [ ] **Step 1: Update README with vehicle boost commands**

Add this section after `车辆诊断导出` in `README.md`:

````markdown
## Vehicle Boost 实验

`configs/vehicle_boost.yaml` 会使用独立输出目录 `outputs/vehicle_boost/` 和独立训练 run `runs/detect/vehicle_boost/`。这个实验复用 baseline 的 stratified split 逻辑，但会在训练列表中重复含 vehicle 标注的图片，优先验证 vehicle recall 能否提升。

推荐命令：

```powershell
python src/prepare_vehicle_boost.py --config configs/vehicle_boost.yaml --repeat-factor 4
python src/train.py --config configs/vehicle_boost.yaml
python src/infer.py --config configs/vehicle_boost.yaml
python src/search_group_thresholds.py --config configs/vehicle_boost.yaml
python src/export_vehicle_diagnostics.py --config configs/vehicle_boost.yaml --output-dir outputs/vehicle_boost/diagnostics/vehicle
python src/compare_experiments.py --baseline outputs/metrics/group_threshold_search.json --experiment outputs/vehicle_boost/metrics/group_threshold_search.json --output-dir outputs/vehicle_boost
```
````

In the outputs list, add:

```markdown
- `outputs/vehicle_boost/`: vehicle boost 实验的 split、metrics、diagnostics 和 comparison 报告。
```

- [ ] **Step 2: Run full unit tests before the real experiment**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Ensure baseline metrics exist**

Run:

```powershell
python src/prepare_data.py --config configs/baseline.yaml
python src/infer.py --config configs/baseline.yaml
python src/search_group_thresholds.py --config configs/baseline.yaml
python src/export_vehicle_diagnostics.py --config configs/baseline.yaml
```

Expected:

- `outputs/splits/val.txt` exists.
- `outputs/predictions/*.txt` exists for 240 validation images.
- `outputs/metrics/group_threshold_search.json` exists.
- `outputs/diagnostics/vehicle/manifest.json` exists.

- [ ] **Step 4: Prepare vehicle boost split**

Run:

```powershell
python src/prepare_vehicle_boost.py --config configs/vehicle_boost.yaml --repeat-factor 4
```

Expected: command exits 0 and prints paths for `train`, `val`, `dataset`, and `summary`.

Verify validation equality:

```powershell
python -c "from pathlib import Path; a=Path('outputs/splits/val.txt').read_text(encoding='utf-8'); b=Path('outputs/vehicle_boost/splits/val.txt').read_text(encoding='utf-8'); print(a == b)"
```

Expected: prints `True`.

- [ ] **Step 5: Train vehicle boost experiment**

Run:

```powershell
python src/train.py --config configs/vehicle_boost.yaml
```

Expected: command exits 0 and prints `best_weights=...runs\detect\vehicle_boost\weights\best.pt`.

If CUDA memory fails at `imgsz: 768`, edit only `configs/vehicle_boost.yaml` to set `batch: 4`, commit the config change, and rerun this step.

- [ ] **Step 6: Run vehicle boost inference**

Run:

```powershell
python src/infer.py --config configs/vehicle_boost.yaml
```

Expected: `predicted_images=240`.

- [ ] **Step 7: Run vehicle boost threshold search**

Run:

```powershell
python src/search_group_thresholds.py --config configs/vehicle_boost.yaml
```

Expected: prints top rows and writes `outputs/vehicle_boost/metrics/group_threshold_search.json`.

- [ ] **Step 8: Export vehicle boost diagnostics**

Run:

```powershell
python src/export_vehicle_diagnostics.py --config configs/vehicle_boost.yaml --output-dir outputs/vehicle_boost/diagnostics/vehicle
```

Expected: prints vehicle TP/FP/FN counts for the experiment and writes `outputs/vehicle_boost/diagnostics/vehicle/manifest.json`.

- [ ] **Step 9: Compare baseline and experiment**

Run:

```powershell
python src/compare_experiments.py --baseline outputs/metrics/group_threshold_search.json --experiment outputs/vehicle_boost/metrics/group_threshold_search.json --output-dir outputs/vehicle_boost
```

Expected: prints `vehicle_recall_delta=... vehicle_fdr_delta=...` and writes:

- `outputs/vehicle_boost/comparison.json`
- `outputs/vehicle_boost/comparison.md`

- [ ] **Step 10: Commit README update**

Run:

```powershell
git add README.md
git commit -m "docs: document vehicle boost experiment"
```

## Task 5: Final Verification

**Files:**
- No source edits expected.

- [ ] **Step 1: Run final tests**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 2: Verify comparison report exists and states the result**

Run:

```powershell
python -c "import json,pathlib; root=pathlib.Path('outputs/vehicle_boost'); comparison=json.load(open(root/'comparison.json', encoding='utf-8')); print(comparison['vehicle']); print((root/'comparison.md').exists())"
```

Expected: prints the vehicle comparison block and `True`.

- [ ] **Step 3: Check git status**

Run:

```powershell
git status --short
```

Expected: no tracked changes. Ignored `data/`, `outputs/`, `runs/`, and model weight files may remain on disk.

## Self-Review

- Spec coverage: Task 1 prevents run-name weight collisions. Task 2 creates the vehicle boost split and config. Task 3 creates the comparison report. Task 4 runs the real experiment and documents it. Task 5 verifies final test and report state.
- Red-flag scan: each code-changing task includes concrete test code, implementation code, commands, and expected outputs.
- Type consistency: config field is consistently `run_name`; output directory is consistently `outputs/vehicle_boost`; comparison output files are consistently `comparison.json` and `comparison.md`.
