# Vehicle Diagnostics Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a vehicle diagnostics exporter that identifies vehicle true positives, false positives, and false negatives, then writes annotated images and manifest files.

**Architecture:** Add reusable per-image matching details to `src/evaluate.py` while preserving the current aggregate evaluation behavior. Build a focused CLI in `src/export_vehicle_diagnostics.py` that loads the validation split, existing predictions, and group thresholds, then exports vehicle-only diagnostic cases. Tests cover matching behavior and synthetic end-to-end diagnostics output.

**Tech Stack:** Python 3, pytest, Pillow, CSV/JSON, existing YOLO text prediction format.

---

## File Structure

- Modify `src/evaluate.py`: add `MatchDetail`, `ImageMatchDetails`, and `match_detections`; refactor `evaluate_image` to use the new helper.
- Modify `tests/test_evaluate.py`: add a focused test proving matching details distinguish vehicle TP, FP, and FN.
- Create `src/export_vehicle_diagnostics.py`: load thresholds, run matching on the validation split, draw vehicle cases, and write CSV/JSON manifests.
- Create `tests/test_export_vehicle_diagnostics.py`: synthetic test for manifest and image export.
- Modify `README.md`: document the vehicle diagnostics command and outputs.

## Task 1: Matching Details Helper

**Files:**
- Modify: `tests/test_evaluate.py`
- Modify: `src/evaluate.py`

- [ ] **Step 1: Write the failing matching-details test**

In `tests/test_evaluate.py`, update the import:

```python
from src.evaluate import (
    Counts,
    evaluate_image,
    evaluate_image_with_group_thresholds,
    evaluate_predictions,
    match_detections,
    summarize_counts,
)
```

Add this test after `test_evaluate_image_filters_predictions_by_group_threshold`:

```python
def test_match_detections_reports_vehicle_tp_fp_and_fn():
    gt = [
        Detection(24, 0.25, 0.5, 0.2, 0.2),
        Detection(24, 0.75, 0.5, 0.2, 0.2),
    ]
    preds = [
        Detection(24, 0.25, 0.5, 0.2, 0.2, 0.90),
        Detection(24, 0.50, 0.5, 0.1, 0.1, 0.80),
    ]

    details = match_detections(
        gt,
        preds,
        width=100,
        height=100,
        group_thresholds={"ship": 0.5, "aircraft": 0.5, "vehicle": 0.1},
    )

    assert [(match.prediction_index, match.ground_truth_index, match.group) for match in details.matches] == [
        (0, 0, "vehicle")
    ]
    assert details.false_positive_indexes == [1]
    assert details.false_negative_indexes == [1]
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```powershell
python -m pytest tests/test_evaluate.py::test_match_detections_reports_vehicle_tp_fp_and_fn -q
```

Expected: FAIL with an import error because `match_detections` does not exist yet.

- [ ] **Step 3: Add matching dataclasses**

In `src/evaluate.py`, add these dataclasses after `Counts`:

```python
@dataclass(frozen=True)
class MatchDetail:
    prediction_index: int
    ground_truth_index: int
    group: str
    iou: float


@dataclass(frozen=True)
class ImageMatchDetails:
    matches: list[MatchDetail]
    false_positive_indexes: list[int]
    false_negative_indexes: list[int]
```

- [ ] **Step 4: Add `match_detections`**

In `src/evaluate.py`, add this function after `_empty_counts`:

```python
def match_detections(
    ground_truth: list[Detection],
    predictions: list[Detection],
    width: int,
    height: int,
    min_confidence: float = 0.0,
    group_thresholds: dict[str, float] | None = None,
) -> ImageMatchDetails:
    matched_gt: set[int] = set()
    matches: list[MatchDetail] = []
    false_positive_indexes: list[int] = []
    gt_boxes = [
        xywhn_to_xyxy(gt.x, gt.y, gt.w, gt.h, width=width, height=height)
        for gt in ground_truth
    ]

    def passes_threshold(prediction: Detection) -> bool:
        if group_thresholds is None:
            return prediction.confidence >= min_confidence
        return prediction.confidence >= group_thresholds.get(class_group(prediction.cls), 0.0)

    filtered_predictions = [
        (index, prediction)
        for index, prediction in enumerate(predictions)
        if passes_threshold(prediction)
    ]
    for prediction_index, prediction in sorted(
        filtered_predictions,
        key=lambda item: item[1].confidence,
        reverse=True,
    ):
        pred_group = class_group(prediction.cls)
        pred_box = xywhn_to_xyxy(
            prediction.x,
            prediction.y,
            prediction.w,
            prediction.h,
            width=width,
            height=height,
        )
        best_index: int | None = None
        best_iou = 0.0
        for ground_truth_index, gt in enumerate(ground_truth):
            if ground_truth_index in matched_gt:
                continue
            gt_group = class_group(gt.cls)
            if gt_group != pred_group:
                continue
            overlap = iou_xyxy(pred_box, gt_boxes[ground_truth_index])
            if overlap >= iou_threshold(gt.cls) and overlap > best_iou:
                best_index = ground_truth_index
                best_iou = overlap

        if best_index is None:
            false_positive_indexes.append(prediction_index)
            continue

        matched_gt.add(best_index)
        matches.append(
            MatchDetail(
                prediction_index=prediction_index,
                ground_truth_index=best_index,
                group=class_group(ground_truth[best_index].cls),
                iou=best_iou,
            )
        )

    false_negative_indexes = [
        index for index in range(len(ground_truth)) if index not in matched_gt
    ]
    return ImageMatchDetails(
        matches=matches,
        false_positive_indexes=false_positive_indexes,
        false_negative_indexes=false_negative_indexes,
    )
```

- [ ] **Step 5: Refactor `evaluate_image` to use the helper**

Replace the body of `evaluate_image` in `src/evaluate.py` with:

```python
    counts = _empty_counts()
    details = match_detections(
        ground_truth,
        predictions,
        width=width,
        height=height,
        min_confidence=min_confidence,
    )

    for match in details.matches:
        gt_group = class_group(ground_truth[match.ground_truth_index].cls)
        counts["overall"].tp += 1
        if gt_group in counts:
            counts[gt_group].tp += 1

    for prediction_index in details.false_positive_indexes:
        pred_group = class_group(predictions[prediction_index].cls)
        counts["overall"].fp += 1
        if pred_group in counts:
            counts[pred_group].fp += 1

    for ground_truth_index in details.false_negative_indexes:
        gt_group = class_group(ground_truth[ground_truth_index].cls)
        counts["overall"].fn += 1
        if gt_group in counts:
            counts[gt_group].fn += 1
    return counts
```

- [ ] **Step 6: Update group-threshold helper to use matching details**

Replace `evaluate_image_with_group_thresholds` in `src/evaluate.py` with:

```python
def evaluate_image_with_group_thresholds(
    ground_truth: list[Detection],
    predictions: list[Detection],
    width: int,
    height: int,
    group_thresholds: dict[str, float],
) -> dict[str, Counts]:
    counts = _empty_counts()
    details = match_detections(
        ground_truth,
        predictions,
        width=width,
        height=height,
        group_thresholds=group_thresholds,
    )

    for match in details.matches:
        gt_group = class_group(ground_truth[match.ground_truth_index].cls)
        counts["overall"].tp += 1
        if gt_group in counts:
            counts[gt_group].tp += 1

    for prediction_index in details.false_positive_indexes:
        pred_group = class_group(predictions[prediction_index].cls)
        counts["overall"].fp += 1
        if pred_group in counts:
            counts[pred_group].fp += 1

    for ground_truth_index in details.false_negative_indexes:
        gt_group = class_group(ground_truth[ground_truth_index].cls)
        counts["overall"].fn += 1
        if gt_group in counts:
            counts[gt_group].fn += 1
    return counts
```

- [ ] **Step 7: Run evaluation tests**

Run:

```powershell
python -m pytest tests/test_evaluate.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit matching helper**

Run:

```powershell
git add tests/test_evaluate.py src/evaluate.py
git commit -m "feat: add detection matching details"
```

## Task 2: Vehicle Diagnostics Exporter

**Files:**
- Create: `tests/test_export_vehicle_diagnostics.py`
- Create: `src/export_vehicle_diagnostics.py`

- [ ] **Step 1: Write the failing exporter test**

Create `tests/test_export_vehicle_diagnostics.py` with:

```python
import csv
import json
from pathlib import Path

from PIL import Image

from src.export_vehicle_diagnostics import export_vehicle_diagnostics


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


def test_export_vehicle_diagnostics_writes_manifest_and_images(tmp_path: Path):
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

    image_path = image_dir / "vehicle_cases.jpg"
    Image.new("RGB", (120, 80), "white").save(image_path)
    (label_dir / "vehicle_cases.txt").write_text(
        "\n".join(
            [
                "24 0.25 0.5 0.2 0.2",
                "24 0.75 0.5 0.2 0.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (prediction_dir / "vehicle_cases.txt").write_text(
        "\n".join(
            [
                "24 0.25 0.5 0.2 0.2 0.90",
                "24 0.50 0.5 0.1 0.1 0.80",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (split_dir / "val.txt").write_text(f"{image_path.resolve().as_posix()}\n", encoding="utf-8")
    config_path = config_dir / "demo.yaml"
    _write_config(config_path)

    counts = export_vehicle_diagnostics(
        config_path,
        output_dir=outputs_dir / "diagnostics" / "vehicle",
        group_thresholds={"ship": 0.5, "aircraft": 0.5, "vehicle": 0.1},
    )

    manifest_json = outputs_dir / "diagnostics" / "vehicle" / "manifest.json"
    manifest_csv = outputs_dir / "diagnostics" / "vehicle" / "manifest.csv"
    rows = json.loads(manifest_json.read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader(manifest_csv.open(encoding="utf-8")))

    assert counts == {"true_positive": 1, "false_positive": 1, "false_negative": 1}
    assert [row["case_type"] for row in rows] == [
        "true_positive",
        "false_positive",
        "false_negative",
    ]
    assert len(csv_rows) == 3
    for row in rows:
        output_image = Path(row["output_image"])
        assert output_image.exists()
        assert output_image.suffix == ".jpg"
```

- [ ] **Step 2: Run the focused exporter test and confirm it fails**

Run:

```powershell
python -m pytest tests/test_export_vehicle_diagnostics.py::test_export_vehicle_diagnostics_writes_manifest_and_images -q
```

Expected: FAIL because `src/export_vehicle_diagnostics.py` does not exist yet.

- [ ] **Step 3: Create exporter module with constants and threshold loading**

Create `src/export_vehicle_diagnostics.py` with:

```python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.evaluate import label_path_for_image, match_detections, prediction_path_for_image
from src.yolo_io import Detection, class_group, read_yolo_file, xywhn_to_xyxy

CASE_DIRECTORIES = {
    "true_positive": "true_positives",
    "false_positive": "false_positives",
    "false_negative": "false_negatives",
}
MANIFEST_FIELDNAMES = [
    "case_type",
    "image",
    "output_image",
    "gt_class",
    "pred_class",
    "confidence",
    "iou",
    "x_center",
    "y_center",
    "width",
    "height",
]


def load_top_group_thresholds(metrics_path: Path) -> dict[str, float]:
    rows = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"No rows found in {metrics_path}")
    top = rows[0]
    return {
        "ship": float(top["ship_threshold"]),
        "aircraft": float(top["aircraft_threshold"]),
        "vehicle": float(top["vehicle_threshold"]),
    }


def resolve_group_thresholds(
    config_outputs_dir: Path,
    ship_threshold: float | None,
    aircraft_threshold: float | None,
    vehicle_threshold: float | None,
    group_thresholds: dict[str, float] | None,
) -> dict[str, float]:
    if group_thresholds is not None:
        return dict(group_thresholds)
    thresholds = load_top_group_thresholds(config_outputs_dir / "metrics" / "group_threshold_search.json")
    if ship_threshold is not None:
        thresholds["ship"] = ship_threshold
    if aircraft_threshold is not None:
        thresholds["aircraft"] = aircraft_threshold
    if vehicle_threshold is not None:
        thresholds["vehicle"] = vehicle_threshold
    return thresholds
```

- [ ] **Step 4: Add drawing and manifest helpers**

Append this code to `src/export_vehicle_diagnostics.py`:

```python
def prepare_output_dirs(output_dir: Path) -> None:
    ensure_dir(output_dir)
    for directory in CASE_DIRECTORIES.values():
        case_dir = ensure_dir(output_dir / directory)
        for image_path in case_dir.glob("*.jpg"):
            image_path.unlink()


def draw_box(
    draw: ImageDraw.ImageDraw,
    detection: Detection,
    width: int,
    height: int,
    color: str,
    label: str,
) -> None:
    x1, y1, x2, y2 = xywhn_to_xyxy(
        detection.x,
        detection.y,
        detection.w,
        detection.h,
        width=width,
        height=height,
    )
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    draw.text((x1 + 2, max(0, y1 - 14)), label, fill=color)


def save_case_image(
    image_path: Path,
    output_path: Path,
    case_type: str,
    ground_truth: Detection | None,
    prediction: Detection | None,
) -> None:
    with Image.open(image_path) as image:
        canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    if case_type == "true_positive":
        if ground_truth is not None:
            draw_box(draw, ground_truth, width, height, "yellow", f"G{ground_truth.cls}")
        if prediction is not None:
            draw_box(draw, prediction, width, height, "orange", f"P{prediction.cls} {prediction.confidence:.2f}")
    elif case_type == "false_positive" and prediction is not None:
        draw_box(draw, prediction, width, height, "red", f"FP {prediction.cls} {prediction.confidence:.2f}")
    elif case_type == "false_negative" and ground_truth is not None:
        draw_box(draw, ground_truth, width, height, "blue", f"FN {ground_truth.cls}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def detection_fields(detection: Detection | None) -> dict[str, float | None]:
    if detection is None:
        return {"x_center": None, "y_center": None, "width": None, "height": None}
    return {
        "x_center": detection.x,
        "y_center": detection.y,
        "width": detection.w,
        "height": detection.h,
    }
```

- [ ] **Step 5: Add export logic**

Append this code to `src/export_vehicle_diagnostics.py`:

```python
def append_manifest_row(
    rows: list[dict[str, str | float | int | None]],
    case_type: str,
    image_path: Path,
    output_path: Path,
    ground_truth: Detection | None,
    prediction: Detection | None,
    iou: float | None,
) -> None:
    row: dict[str, str | float | int | None] = {
        "case_type": case_type,
        "image": image_path.resolve().as_posix(),
        "output_image": output_path.resolve().as_posix(),
        "gt_class": None if ground_truth is None else ground_truth.cls,
        "pred_class": None if prediction is None else prediction.cls,
        "confidence": None if prediction is None else prediction.confidence,
        "iou": iou,
    }
    row.update(detection_fields(prediction if prediction is not None else ground_truth))
    rows.append(row)


def write_manifest(output_dir: Path, rows: list[dict[str, str | float | int | None]]) -> None:
    json_path = output_dir / "manifest.json"
    csv_path = output_dir / "manifest.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def export_vehicle_diagnostics(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    ship_threshold: float | None = None,
    aircraft_threshold: float | None = None,
    vehicle_threshold: float | None = None,
    group_thresholds: dict[str, float] | None = None,
) -> dict[str, int]:
    config = load_config(config_path)
    thresholds = resolve_group_thresholds(
        config.outputs_dir,
        ship_threshold=ship_threshold,
        aircraft_threshold=aircraft_threshold,
        vehicle_threshold=vehicle_threshold,
        group_thresholds=group_thresholds,
    )
    diagnostics_dir = Path(output_dir) if output_dir is not None else config.outputs_dir / "diagnostics" / "vehicle"
    prepare_output_dirs(diagnostics_dir)

    val_list = config.outputs_dir / "splits" / "val.txt"
    if not val_list.exists():
        raise FileNotFoundError(f"Validation split not found: {val_list}")

    predictions_dir = config.outputs_dir / "predictions"
    manifest_rows: list[dict[str, str | float | int | None]] = []
    counts = {"true_positive": 0, "false_positive": 0, "false_negative": 0}

    for line in val_list.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        image_path = Path(line)
        ground_truth = read_yolo_file(label_path_for_image(image_path), has_confidence=False)
        predictions = read_yolo_file(
            prediction_path_for_image(predictions_dir, image_path),
            has_confidence=True,
        )
        with Image.open(image_path) as image:
            width, height = image.size
        details = match_detections(
            ground_truth,
            predictions,
            width=width,
            height=height,
            group_thresholds=thresholds,
        )

        for match in details.matches:
            if match.group != "vehicle":
                continue
            case_type = "true_positive"
            index = counts[case_type]
            output_path = diagnostics_dir / CASE_DIRECTORIES[case_type] / f"{image_path.stem}_tp_{index:03d}.jpg"
            gt = ground_truth[match.ground_truth_index]
            prediction = predictions[match.prediction_index]
            save_case_image(image_path, output_path, case_type, gt, prediction)
            append_manifest_row(manifest_rows, case_type, image_path, output_path, gt, prediction, match.iou)
            counts[case_type] += 1

        for prediction_index in details.false_positive_indexes:
            prediction = predictions[prediction_index]
            if class_group(prediction.cls) != "vehicle":
                continue
            case_type = "false_positive"
            index = counts[case_type]
            output_path = diagnostics_dir / CASE_DIRECTORIES[case_type] / f"{image_path.stem}_fp_{index:03d}.jpg"
            save_case_image(image_path, output_path, case_type, None, prediction)
            append_manifest_row(manifest_rows, case_type, image_path, output_path, None, prediction, None)
            counts[case_type] += 1

        for ground_truth_index in details.false_negative_indexes:
            gt = ground_truth[ground_truth_index]
            if class_group(gt.cls) != "vehicle":
                continue
            case_type = "false_negative"
            index = counts[case_type]
            output_path = diagnostics_dir / CASE_DIRECTORIES[case_type] / f"{image_path.stem}_fn_{index:03d}.jpg"
            save_case_image(image_path, output_path, case_type, gt, None)
            append_manifest_row(manifest_rows, case_type, image_path, output_path, gt, None, None)
            counts[case_type] += 1

    write_manifest(diagnostics_dir, manifest_rows)
    return counts
```

- [ ] **Step 6: Add CLI entry point**

Append this code to `src/export_vehicle_diagnostics.py`:

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Export vehicle TP/FP/FN diagnostic images.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Directory for vehicle diagnostics.")
    parser.add_argument("--ship-threshold", type=float, default=None)
    parser.add_argument("--aircraft-threshold", type=float, default=None)
    parser.add_argument("--vehicle-threshold", type=float, default=None)
    args = parser.parse_args()

    counts = export_vehicle_diagnostics(
        args.config,
        output_dir=args.output_dir,
        ship_threshold=args.ship_threshold,
        aircraft_threshold=args.aircraft_threshold,
        vehicle_threshold=args.vehicle_threshold,
    )
    print(
        "vehicle true_positive={true_positive} false_positive={false_positive} "
        "false_negative={false_negative}".format(**counts)
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run exporter tests**

Run:

```powershell
python -m pytest tests/test_export_vehicle_diagnostics.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit exporter work**

Run:

```powershell
git add tests/test_export_vehicle_diagnostics.py src/export_vehicle_diagnostics.py
git commit -m "feat: export vehicle diagnostics"
```

## Task 3: Documentation And Real Baseline Export

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README command list**

In the Quick Start command block in `README.md`, add:

```powershell
python src/export_vehicle_diagnostics.py --config configs/demo.yaml
```

In the output list, add:

```markdown
- `outputs/diagnostics/vehicle/`: 车辆 TP、FP、FN 诊断图片和 `manifest.csv/json`。
```

After the "分组阈值搜索" section, add:

```markdown
## 车辆诊断导出

`src/export_vehicle_diagnostics.py` 会复用当前验证集、预测文件和 `group_threshold_search.json` 的 top row 阈值，导出车辆 true positive、false positive、false negative 的带框样例图，并写出 `outputs/diagnostics/vehicle/manifest.csv/json`。这个步骤不重新训练、不重新推理，适合分析 vehicle 召回低和误检高的原因。
```

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Run real baseline diagnostics export**

Run:

```powershell
python src/export_vehicle_diagnostics.py --config configs/baseline.yaml
```

Expected: command exits 0 and prints vehicle true-positive, false-positive, and false-negative counts.

- [ ] **Step 4: Verify manifest and image counts**

Run:

```powershell
python -c "import csv,json,pathlib; root=pathlib.Path('outputs/diagnostics/vehicle'); rows=json.load(open(root/'manifest.json', encoding='utf-8')); csv_rows=list(csv.DictReader(open(root/'manifest.csv', encoding='utf-8'))); print(len(rows), len(csv_rows)); print({k: sum(1 for r in rows if r['case_type']==k) for k in ['true_positive','false_positive','false_negative']}); print(len(list((root/'true_positives').glob('*.jpg'))), len(list((root/'false_positives').glob('*.jpg'))), len(list((root/'false_negatives').glob('*.jpg'))))"
```

Expected: JSON and CSV row counts match, and image counts match case counts.

- [ ] **Step 5: Commit README update**

Run:

```powershell
git add README.md
git commit -m "docs: document vehicle diagnostics export"
```

## Task 4: Final Verification

**Files:**
- No source edits expected.

- [ ] **Step 1: Run final unit tests**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 2: Check diagnostics outputs**

Run:

```powershell
python -c "import json,pathlib; root=pathlib.Path('outputs/diagnostics/vehicle'); rows=json.load(open(root/'manifest.json', encoding='utf-8')); print('rows', len(rows)); print('first', rows[0] if rows else None); print('csv_exists', (root/'manifest.csv').exists())"
```

Expected: manifest rows exist, `manifest.csv` exists, and the first row contains `case_type`, `image`, and `output_image`.

- [ ] **Step 3: Check git status**

Run:

```powershell
git status --short
```

Expected: no tracked source or docs changes remain unstaged or uncommitted. Ignored outputs can remain on disk.

## Self-Review

- Spec coverage: Task 1 adds reusable per-image match details. Task 2 exports vehicle TP/FP/FN images and manifests. Task 3 documents the CLI and verifies real baseline output. Task 4 completes final verification.
- Red-flag scan: every code-changing step includes exact code snippets and exact commands; no unresolved gaps remain.
- Type consistency: case types are consistently `true_positive`, `false_positive`, and `false_negative`; manifest fields match the spec; threshold dictionaries use `ship`, `aircraft`, and `vehicle`.
