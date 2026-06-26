from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DemoConfig, ensure_dir, load_config
from src.yolo_io import Detection, class_group, iou_xyxy, read_yolo_file, xywhn_to_xyxy

METRIC_GROUPS = ("overall", "ship", "aircraft", "vehicle")


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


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


def iou_threshold(cls: int) -> float:
    return 0.35 if class_group(cls) == "vehicle" else 0.50


def _empty_counts() -> dict[str, Counts]:
    return {group: Counts() for group in METRIC_GROUPS}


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


def evaluate_image(
    ground_truth: list[Detection],
    predictions: list[Detection],
    width: int,
    height: int,
    min_confidence: float = 0.0,
) -> dict[str, Counts]:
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


def merge_counts(image_counts: list[dict[str, Counts]]) -> dict[str, Counts]:
    merged = _empty_counts()
    for counts in image_counts:
        for group, group_counts in counts.items():
            if group not in merged:
                merged[group] = Counts()
            merged[group].add(group_counts)
    return merged


def summarize_counts(counts: dict[str, Counts]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for group, group_counts in counts.items():
        tp = group_counts.tp
        fp = group_counts.fp
        fn = group_counts.fn
        recall_denominator = tp + fn
        fdr_denominator = fp + tp
        summary[group] = {
            **asdict(group_counts),
            "recall": 0.0 if recall_denominator == 0 else tp / recall_denominator,
            "fdr": 0.0 if fdr_denominator == 0 else fp / fdr_denominator,
        }
    return summary


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        images_index = parts.index("images")
        if parts[images_index + 1] == "train":
            parts[images_index] = "labels"
            return Path(*parts).with_suffix(".txt")
    except (ValueError, IndexError):
        pass
    return image_path.parent.parent.parent / "labels" / "train" / f"{image_path.stem}.txt"


def prediction_path_for_image(predictions_dir: Path, image_path: Path) -> Path:
    return predictions_dir / f"{image_path.stem}.txt"


def _evaluate_split_from_config(
    config: DemoConfig,
    min_confidence: float,
) -> dict[str, dict[str, float | int]]:
    val_list = config.outputs_dir / "splits" / "val.txt"
    if not val_list.exists():
        raise FileNotFoundError(f"Validation split not found: {val_list}")

    predictions_dir = config.outputs_dir / "predictions"
    image_counts: list[dict[str, Counts]] = []
    for line in val_list.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        image_path = Path(line)
        label_path = label_path_for_image(image_path)
        pred_path = prediction_path_for_image(predictions_dir, image_path)
        with Image.open(image_path) as image:
            width, height = image.size
        ground_truth = read_yolo_file(label_path, has_confidence=False)
        predictions = read_yolo_file(pred_path, has_confidence=True)
        image_counts.append(
            evaluate_image(
                ground_truth,
                predictions,
                width=width,
                height=height,
                min_confidence=min_confidence,
            )
        )

    summary = summarize_counts(merge_counts(image_counts))
    metrics_dir = ensure_dir(config.outputs_dir / "metrics")
    json_path = metrics_dir / "metrics.json"
    csv_path = metrics_dir / "metrics.csv"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["group", "tp", "fp", "fn", "recall", "fdr"])
        writer.writeheader()
        for group, values in summary.items():
            writer.writerow({"group": group, **values})
    return summary


def evaluate_split(
    config_path: str | Path,
    min_confidence: float | None = None,
) -> dict[str, dict[str, float | int]]:
    config = load_config(config_path)
    threshold = config.conf if min_confidence is None else min_confidence
    return _evaluate_split_from_config(config, min_confidence=threshold)


def evaluate_predictions(config_path: str | Path) -> dict[str, dict[str, float | int]]:
    return evaluate_split(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO predictions with competition-style metrics.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    parser.add_argument("--min-confidence", type=float, default=None, help="Override configured confidence threshold.")
    args = parser.parse_args()

    summary = evaluate_split(args.config, min_confidence=args.min_confidence)
    for group, values in summary.items():
        print(
            f"{group}: TP={values['tp']} FP={values['fp']} FN={values['fn']} "
            f"Recall={values['recall']:.4f} FDR={values['fdr']:.4f}"
        )


if __name__ == "__main__":
    main()
