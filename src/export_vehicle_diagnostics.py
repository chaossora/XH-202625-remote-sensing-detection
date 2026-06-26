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
    if ship_threshold is not None and aircraft_threshold is not None and vehicle_threshold is not None:
        return {
            "ship": ship_threshold,
            "aircraft": aircraft_threshold,
            "vehicle": vehicle_threshold,
        }
    thresholds = load_top_group_thresholds(config_outputs_dir / "metrics" / "group_threshold_search.json")
    if ship_threshold is not None:
        thresholds["ship"] = ship_threshold
    if aircraft_threshold is not None:
        thresholds["aircraft"] = aircraft_threshold
    if vehicle_threshold is not None:
        thresholds["vehicle"] = vehicle_threshold
    return thresholds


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
