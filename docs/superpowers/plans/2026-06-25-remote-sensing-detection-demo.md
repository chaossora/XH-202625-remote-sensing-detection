# Remote Sensing Detection Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible end-to-end YOLO-style demo for the remote sensing detection competition dataset.

**Architecture:** The project is a small Python CLI toolkit with focused scripts for preparation, training, inference, evaluation, and visualization. Shared parsing, box math, and configuration helpers live in `src/` and are tested independently before the user-facing commands are wired together.

**Tech Stack:** Python 3.11+, PyYAML, Pillow, pytest, and Ultralytics YOLO for the optional training/inference path.

---

## File Structure

- `.gitignore`: keep extracted data, model weights, runs, and generated outputs out of git.
- `requirements.txt`: runtime and test dependencies.
- `README.md`: Chinese quickstart for running the demo pipeline.
- `configs/demo.yaml`: default demo settings.
- `src/config.py`: load and validate YAML config values.
- `src/yolo_io.py`: read/write YOLO labels, convert boxes, compute IoU, map classes to competition groups.
- `src/prepare_data.py`: extract `数据集.zip`, validate image/label pairs, create deterministic split files and derived dataset YAML.
- `src/evaluate.py`: implement competition-style TP/FP/FN matching and metric export.
- `src/train.py`: train a lightweight Ultralytics model from the prepared split YAML.
- `src/infer.py`: run Ultralytics inference and export prediction text files.
- `src/visualize.py`: draw ground-truth and prediction boxes on validation samples.
- `tests/`: focused unit tests for box math, preparation, evaluation, and visualization.
- `outputs/`: generated at runtime; ignored by git.

## Task 1: Project Hygiene And Skeleton

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `README.md`
- Create: `configs/demo.yaml`
- Create: `src/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create ignore rules**

Write `.gitignore`:

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.venv/
venv/

data/
outputs/
runs/
weights/
*.pt
*.onnx

数据集/
```

- [ ] **Step 2: Create dependencies**

Write `requirements.txt`:

```text
ultralytics>=8.3.0
PyYAML>=6.0.1
Pillow>=10.0.0
pytest>=8.0.0
```

- [ ] **Step 3: Create demo config**

Write `configs/demo.yaml`:

```yaml
zip_path: 数据集.zip
data_dir: data
outputs_dir: outputs
seed: 20260625
train_limit: 320
val_limit: 80
val_ratio: 0.18
model: yolov8n.pt
imgsz: 640
epochs: 1
batch: 8
device: cpu
conf: 0.25
visualize_limit: 12
class_groups:
  ship: [0, 1, 2, 3]
  aircraft: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
  vehicle: [24]
```

- [ ] **Step 4: Create package and test support files**

Write `src/__init__.py`:

```python
"""Remote sensing detection competition demo toolkit."""
```

Write `tests/conftest.py`:

```python
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
```

- [ ] **Step 5: Create README quickstart**

Write `README.md` with:

```markdown
# 光学遥感目标检测比赛 Demo

这个仓库把 `比赛评分方案-V1.5.pdf` 和 `数据集.zip` 包装成一个可跑通的端到端 demo：准备数据、切分验证集、训练轻量 YOLO、推理、按题面规则评测、输出可视化图片。

## 快速开始

```powershell
python -m pip install -r requirements.txt
python src/prepare_data.py --config configs/demo.yaml
python src/train.py --config configs/demo.yaml
python src/infer.py --config configs/demo.yaml
python src/evaluate.py --config configs/demo.yaml
python src/visualize.py --config configs/demo.yaml
```

首次验证流程可先只运行：

```powershell
python src/prepare_data.py --config configs/demo.yaml
pytest -q
```

## 输出

- `outputs/splits/train.txt` 和 `outputs/splits/val.txt`: 固定随机种子生成的数据列表。
- `outputs/dataset_demo.yaml`: 给 Ultralytics 使用的派生数据集配置。
- `outputs/predictions/*.txt`: 推理结果，格式为 `class x_center y_center width height confidence`。
- `outputs/metrics/metrics.json` 和 `outputs/metrics/metrics.csv`: TP、FP、FN、Recall、FDR 指标。
- `outputs/visualizations/*.jpg`: 叠加真值框和预测框的样例图。

## 说明

当前版本是 smoke demo，不承诺达到比赛门槛。评分文档中的车辆 IoU 阈值按 0.35，其它目标按 0.50；类别分组依据 `dataset.yaml` 的类别名推断。
```

- [ ] **Step 6: Run skeleton checks**

Run:

```powershell
python -m pytest -q
```

Expected: pytest starts and reports no tests or passes the empty suite without import errors.

- [ ] **Step 7: Commit skeleton**

Run:

```powershell
git add .gitignore requirements.txt README.md configs/demo.yaml src/__init__.py tests/conftest.py
git commit -m "chore: add demo project skeleton"
```

Expected: commit succeeds without adding `数据集.zip`.

## Task 2: Shared Config And YOLO Utilities

**Files:**
- Create: `src/config.py`
- Create: `src/yolo_io.py`
- Create: `tests/test_yolo_io.py`

- [ ] **Step 1: Write failing utility tests**

Write `tests/test_yolo_io.py`:

```python
from pathlib import Path

import pytest

from src.yolo_io import (
    Detection,
    class_group,
    iou_xyxy,
    read_yolo_file,
    write_yolo_predictions,
    xywhn_to_xyxy,
    xyxy_to_xywhn,
)


def test_box_conversion_round_trip():
    xyxy = xywhn_to_xyxy(0.5, 0.5, 0.25, 0.5, width=400, height=200)
    assert xyxy == pytest.approx((150.0, 50.0, 250.0, 150.0))
    xywhn = xyxy_to_xywhn(*xyxy, width=400, height=200)
    assert xywhn == pytest.approx((0.5, 0.5, 0.25, 0.5))


def test_iou_xyxy():
    assert iou_xyxy((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25 / 175)
    assert iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_read_and_write_yolo_files(tmp_path: Path):
    label_path = tmp_path / "sample.txt"
    label_path.write_text("24 0.5 0.5 0.2 0.1\n", encoding="utf-8")
    labels = read_yolo_file(label_path, has_confidence=False)
    assert labels == [Detection(cls=24, x=0.5, y=0.5, w=0.2, h=0.1, confidence=1.0)]

    pred_path = tmp_path / "pred.txt"
    write_yolo_predictions(pred_path, [Detection(cls=24, x=0.5, y=0.5, w=0.2, h=0.1, confidence=0.875)])
    assert pred_path.read_text(encoding="utf-8").strip() == "24 0.500000 0.500000 0.200000 0.100000 0.875000"


def test_class_group_mapping():
    assert class_group(0) == "ship"
    assert class_group(7) == "aircraft"
    assert class_group(24) == "vehicle"
    assert class_group(99) == "unknown"
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_yolo_io.py -q
```

Expected: FAIL because `src.yolo_io` does not exist.

- [ ] **Step 3: Implement config loader**

Create `src/config.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DemoConfig:
    zip_path: Path
    data_dir: Path
    outputs_dir: Path
    seed: int
    train_limit: int
    val_limit: int
    val_ratio: float
    model: str
    imgsz: int
    epochs: int
    batch: int
    device: str
    conf: float
    visualize_limit: int
    class_groups: dict[str, list[int]]


def load_config(path: str | Path) -> DemoConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base = config_path.parent.parent

    def path_value(key: str) -> Path:
        value = Path(str(data[key]))
        return value if value.is_absolute() else (base / value)

    required = [
        "zip_path", "data_dir", "outputs_dir", "seed", "train_limit", "val_limit",
        "val_ratio", "model", "imgsz", "epochs", "batch", "device", "conf",
        "visualize_limit", "class_groups",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(missing)}")

    return DemoConfig(
        zip_path=path_value("zip_path"),
        data_dir=path_value("data_dir"),
        outputs_dir=path_value("outputs_dir"),
        seed=int(data["seed"]),
        train_limit=int(data["train_limit"]),
        val_limit=int(data["val_limit"]),
        val_ratio=float(data["val_ratio"]),
        model=str(data["model"]),
        imgsz=int(data["imgsz"]),
        epochs=int(data["epochs"]),
        batch=int(data["batch"]),
        device=str(data["device"]),
        conf=float(data["conf"]),
        visualize_limit=int(data["visualize_limit"]),
        class_groups={str(k): [int(v) for v in values] for k, values in dict(data["class_groups"]).items()},
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
```

- [ ] **Step 4: Implement YOLO utilities**

Create `src/yolo_io.py` with the `Detection` dataclass and functions used by the tests:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    cls: int
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0


def xywhn_to_xyxy(x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[float, float, float, float]:
    box_w = w * width
    box_h = h * height
    cx = x * width
    cy = y * height
    return (cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2)


def xyxy_to_xywhn(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[float, float, float, float]:
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    cx = x1 + box_w / 2
    cy = y1 + box_h / 2
    return (cx / width, cy / height, box_w / width, box_h / height)


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def read_yolo_file(path: Path, has_confidence: bool) -> list[Detection]:
    if not path.exists():
        return []
    detections: list[Detection] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        expected = 6 if has_confidence else 5
        if len(parts) != expected:
            raise ValueError(f"{path}:{line_number} expected {expected} fields, got {len(parts)}")
        cls, x, y, w, h = parts[:5]
        confidence = parts[5] if has_confidence else "1.0"
        detections.append(Detection(int(cls), float(x), float(y), float(w), float(h), float(confidence)))
    return detections


def write_yolo_predictions(path: Path, detections: list[Detection]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{d.cls} {d.x:.6f} {d.y:.6f} {d.w:.6f} {d.h:.6f} {d.confidence:.6f}"
        for d in detections
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def class_group(cls: int) -> str:
    if 0 <= cls <= 3:
        return "ship"
    if 4 <= cls <= 23:
        return "aircraft"
    if cls == 24:
        return "vehicle"
    return "unknown"
```

- [ ] **Step 5: Run tests**

Run:

```powershell
python -m pytest tests/test_yolo_io.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit utilities**

Run:

```powershell
git add src/config.py src/yolo_io.py tests/test_yolo_io.py
git commit -m "feat: add yolo utility helpers"
```

Expected: commit succeeds.

## Task 3: Dataset Preparation

**Files:**
- Create: `src/prepare_data.py`
- Create: `tests/test_prepare_data.py`

- [ ] **Step 1: Write failing preparation tests**

Write `tests/test_prepare_data.py`:

```python
from pathlib import Path

import pytest

from src.prepare_data import ImageLabelPair, create_split, discover_pairs


def test_discover_pairs_matches_images_and_labels(tmp_path: Path):
    root = tmp_path / "data"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "dataset.yaml").write_text("names: {0: HM}\n", encoding="utf-8")
    (root / "images" / "train" / "a.jpg").write_bytes(b"jpg")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    pairs = discover_pairs(root)

    assert pairs == [ImageLabelPair(image=root / "images" / "train" / "a.jpg", label=root / "labels" / "train" / "a.txt")]


def test_discover_pairs_fails_on_missing_label(tmp_path: Path):
    root = tmp_path / "data"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "dataset.yaml").write_text("names: {0: HM}\n", encoding="utf-8")
    (root / "images" / "train" / "a.jpg").write_bytes(b"jpg")

    with pytest.raises(ValueError, match="missing labels"):
        discover_pairs(root)


def test_create_split_is_deterministic():
    pairs = [ImageLabelPair(Path(f"img_{i}.jpg"), Path(f"img_{i}.txt")) for i in range(20)]

    first = create_split(pairs, seed=7, train_limit=8, val_limit=4, val_ratio=0.2)
    second = create_split(pairs, seed=7, train_limit=8, val_limit=4, val_ratio=0.2)

    assert first == second
    assert len(first.train) == 8
    assert len(first.val) == 4
    assert set(first.train).isdisjoint(first.val)
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: FAIL because `src.prepare_data` does not exist.

- [ ] **Step 3: Implement preparation module**

Create `src/prepare_data.py` with:

- `ImageLabelPair` and `Split` dataclasses.
- `extract_zip_if_needed(zip_path, data_dir)`.
- `discover_pairs(data_dir)`.
- `create_split(pairs, seed, train_limit, val_limit, val_ratio)`.
- `write_split_outputs(split, outputs_dir, data_dir)`.
- `main()` accepting `--config`.

The CLI must print image count, label count, train split size, val split size, and output paths.

- [ ] **Step 4: Run preparation tests**

Run:

```powershell
python -m pytest tests/test_prepare_data.py -q
```

Expected: PASS.

- [ ] **Step 5: Run real dataset preparation**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected:

- `data/dataset.yaml` exists.
- `outputs/splits/train.txt` exists with 320 lines.
- `outputs/splits/val.txt` exists with 80 lines.
- `outputs/dataset_demo.yaml` exists.

- [ ] **Step 6: Commit preparation**

Run:

```powershell
git add src/prepare_data.py tests/test_prepare_data.py
git commit -m "feat: prepare demo dataset splits"
```

Expected: commit succeeds without adding `data/` or `outputs/`.

## Task 4: Competition Evaluator

**Files:**
- Create: `src/evaluate.py`
- Create: `tests/test_evaluate.py`

- [ ] **Step 1: Write failing evaluator tests**

Write `tests/test_evaluate.py`:

```python
from src.evaluate import Counts, evaluate_image, summarize_counts
from src.yolo_io import Detection


def test_evaluate_image_counts_tp_fp_fn_and_duplicate_fp():
    gt = [Detection(24, 0.5, 0.5, 0.2, 0.2)]
    preds = [
        Detection(24, 0.5, 0.5, 0.2, 0.2, 0.90),
        Detection(24, 0.5, 0.5, 0.2, 0.2, 0.80),
    ]

    counts = evaluate_image(gt, preds, width=100, height=100)

    assert counts["overall"].tp == 1
    assert counts["overall"].fp == 1
    assert counts["overall"].fn == 0
    assert counts["vehicle"].tp == 1
    assert counts["vehicle"].fp == 1


def test_vehicle_uses_lower_iou_threshold_than_aircraft():
    gt_vehicle = [Detection(24, 0.5, 0.5, 0.4, 0.4)]
    pred_vehicle = [Detection(24, 0.58, 0.5, 0.4, 0.4, 0.9)]
    vehicle_counts = evaluate_image(gt_vehicle, pred_vehicle, width=100, height=100)

    gt_aircraft = [Detection(4, 0.5, 0.5, 0.4, 0.4)]
    pred_aircraft = [Detection(4, 0.58, 0.5, 0.4, 0.4, 0.9)]
    aircraft_counts = evaluate_image(gt_aircraft, pred_aircraft, width=100, height=100)

    assert vehicle_counts["overall"].tp == 1
    assert aircraft_counts["overall"].tp == 0
    assert aircraft_counts["overall"].fp == 1
    assert aircraft_counts["overall"].fn == 1


def test_summarize_counts_handles_zero_division():
    summary = summarize_counts({"overall": Counts(tp=0, fp=0, fn=0)})

    assert summary["overall"]["recall"] == 0.0
    assert summary["overall"]["fdr"] == 0.0
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_evaluate.py -q
```

Expected: FAIL because `src.evaluate` does not exist.

- [ ] **Step 3: Implement evaluator**

Create `src/evaluate.py` with:

- `Counts` dataclass with `tp`, `fp`, and `fn`.
- `iou_threshold(cls)` returning `0.35` for class `24` and `0.50` otherwise.
- `evaluate_image(gt, preds, width, height)` processing predictions by descending confidence and enforcing one match per prediction and one match per ground truth.
- `merge_counts(all_counts)`.
- `summarize_counts(counts)` returning raw counts plus `recall` and `fdr`.
- CLI `main()` that reads `outputs/splits/val.txt`, label files, prediction files, image sizes via Pillow, and writes `outputs/metrics/metrics.json` plus `outputs/metrics/metrics.csv`.

- [ ] **Step 4: Run evaluator tests**

Run:

```powershell
python -m pytest tests/test_evaluate.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit evaluator**

Run:

```powershell
git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: add competition evaluator"
```

Expected: commit succeeds.

## Task 5: Training And Inference Commands

**Files:**
- Create: `src/train.py`
- Create: `src/infer.py`
- Create: `tests/test_infer_helpers.py`

- [ ] **Step 1: Write failing inference helper tests**

Write `tests/test_infer_helpers.py`:

```python
from pathlib import Path

from src.infer import prediction_path_for_image, resolve_weights


def test_prediction_path_for_image_uses_stem(tmp_path: Path):
    out = prediction_path_for_image(tmp_path, Path("a/b/c/sample.jpg"))
    assert out == tmp_path / "sample.txt"


def test_resolve_weights_prefers_trained_best(tmp_path: Path):
    best = tmp_path / "runs" / "detect" / "demo" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")

    assert resolve_weights(tmp_path / "runs" / "detect" / "demo", "fallback.pt") == best
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_infer_helpers.py -q
```

Expected: FAIL because `src.infer` does not exist.

- [ ] **Step 3: Implement `src/train.py`**

Create a CLI that:

- Loads config.
- Requires `outputs/dataset_demo.yaml`.
- Imports `YOLO` from `ultralytics`.
- Calls `YOLO(config.model).train(data=..., imgsz=..., epochs=..., batch=..., device=..., project="runs/detect", name="demo", exist_ok=True)`.
- Prints the expected best weight path.

- [ ] **Step 4: Implement `src/infer.py`**

Create helpers `resolve_weights(run_dir, fallback_model)` and `prediction_path_for_image(predictions_dir, image_path)`. The CLI must:

- Load the best trained weight from `runs/detect/demo/weights/best.pt` when present.
- Fall back to `config.model` if no trained weight exists.
- Read validation images from `outputs/splits/val.txt`.
- Run Ultralytics prediction.
- Write one prediction text file per validation image under `outputs/predictions/`.

- [ ] **Step 5: Run helper tests**

Run:

```powershell
python -m pytest tests/test_infer_helpers.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit training and inference commands**

Run:

```powershell
git add src/train.py src/infer.py tests/test_infer_helpers.py
git commit -m "feat: add training and inference commands"
```

Expected: commit succeeds.

## Task 6: Visualization Command

**Files:**
- Create: `src/visualize.py`
- Create: `tests/test_visualize.py`

- [ ] **Step 1: Write failing visualization test**

Write `tests/test_visualize.py`:

```python
from pathlib import Path

from PIL import Image

from src.visualize import draw_sample
from src.yolo_io import Detection


def test_draw_sample_writes_image(tmp_path: Path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 80), "white").save(image_path)
    output_path = tmp_path / "viz.jpg"

    draw_sample(
        image_path=image_path,
        output_path=output_path,
        ground_truth=[Detection(0, 0.5, 0.5, 0.4, 0.4)],
        predictions=[Detection(0, 0.5, 0.5, 0.3, 0.3, 0.8)],
    )

    assert output_path.exists()
    assert Image.open(output_path).size == (100, 80)
```

- [ ] **Step 2: Run test to verify failure**

Run:

```powershell
python -m pytest tests/test_visualize.py -q
```

Expected: FAIL because `src.visualize` does not exist.

- [ ] **Step 3: Implement visualization**

Create `src/visualize.py` with:

- `draw_sample(image_path, output_path, ground_truth, predictions)` using Pillow.
- Green boxes for ground truth, red boxes for predictions.
- CLI that reads validation images, labels, and predictions, then writes up to `visualize_limit` images under `outputs/visualizations/`.

- [ ] **Step 4: Run visualization tests**

Run:

```powershell
python -m pytest tests/test_visualize.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit visualization**

Run:

```powershell
git add src/visualize.py tests/test_visualize.py
git commit -m "feat: add detection visualization"
```

Expected: commit succeeds.

## Task 7: End-To-End Smoke Verification

**Files:**
- Modify: `README.md`
- Generated only: `data/`, `outputs/`, `runs/`

- [ ] **Step 1: Run all unit tests**

Run:

```powershell
python -m pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Prepare the real dataset**

Run:

```powershell
python src/prepare_data.py --config configs/demo.yaml
```

Expected: split files and `outputs/dataset_demo.yaml` exist.

- [ ] **Step 3: Run a training smoke test**

Run:

```powershell
python src/train.py --config configs/demo.yaml
```

Expected: `runs/detect/demo/weights/best.pt` exists. If Ultralytics cannot download the fallback model because the network is unavailable, record that limitation in the final status.

- [ ] **Step 4: Run inference**

Run:

```powershell
python src/infer.py --config configs/demo.yaml
```

Expected: `outputs/predictions/` contains prediction text files for validation images.

- [ ] **Step 5: Run evaluation**

Run:

```powershell
python src/evaluate.py --config configs/demo.yaml
```

Expected: `outputs/metrics/metrics.json` and `outputs/metrics/metrics.csv` exist and contain `overall`, `ship`, `aircraft`, and `vehicle` rows.

- [ ] **Step 6: Run visualization**

Run:

```powershell
python src/visualize.py --config configs/demo.yaml
```

Expected: `outputs/visualizations/` contains annotated JPG files.

- [ ] **Step 7: Update README with observed smoke results**

Add the verified command sequence and generated artifact names to `README.md`. State clearly that smoke metrics are not competition-quality results.

- [ ] **Step 8: Commit final docs**

Run:

```powershell
git add README.md
git commit -m "docs: document smoke demo results"
```

Expected: commit succeeds.
