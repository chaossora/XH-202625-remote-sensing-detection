from pathlib import Path

from PIL import Image

from src.evaluate import (
    Counts,
    evaluate_image,
    evaluate_image_with_group_thresholds,
    evaluate_predictions,
    match_detections,
    summarize_counts,
)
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
    pred_vehicle = [Detection(24, 0.68, 0.5, 0.4, 0.4, 0.9)]
    vehicle_counts = evaluate_image(gt_vehicle, pred_vehicle, width=100, height=100)

    gt_aircraft = [Detection(4, 0.5, 0.5, 0.4, 0.4)]
    pred_aircraft = [Detection(4, 0.68, 0.5, 0.4, 0.4, 0.9)]
    aircraft_counts = evaluate_image(gt_aircraft, pred_aircraft, width=100, height=100)

    assert vehicle_counts["overall"].tp == 1
    assert aircraft_counts["overall"].tp == 0
    assert aircraft_counts["overall"].fp == 1
    assert aircraft_counts["overall"].fn == 1


def test_aircraft_subclasses_match_within_competition_group():
    gt = [Detection(4, 0.5, 0.5, 0.2, 0.2)]
    preds = [Detection(5, 0.5, 0.5, 0.2, 0.2, 0.9)]

    counts = evaluate_image(gt, preds, width=100, height=100)

    assert counts["overall"].tp == 1
    assert counts["aircraft"].tp == 1


def test_summarize_counts_handles_zero_division():
    summary = summarize_counts({"overall": Counts(tp=0, fp=0, fn=0)})

    assert summary["overall"]["recall"] == 0.0
    assert summary["overall"]["fdr"] == 0.0


def test_summarize_counts_reports_precision_style_fdr():
    summary = summarize_counts({"overall": Counts(tp=3, fp=1, fn=2)})

    assert summary["overall"]["recall"] == 0.6
    assert summary["overall"]["fdr"] == 0.25


def test_evaluate_image_filters_predictions_below_min_confidence():
    gt = [Detection(24, 0.5, 0.5, 0.2, 0.2)]
    preds = [Detection(24, 0.5, 0.5, 0.2, 0.2, 0.2)]

    counts = evaluate_image(gt, preds, width=100, height=100, min_confidence=0.5)

    assert counts["overall"].tp == 0
    assert counts["overall"].fp == 0
    assert counts["overall"].fn == 1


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


def test_evaluate_predictions_uses_configured_confidence(tmp_path: Path):
    data_dir = tmp_path / "data"
    outputs_dir = tmp_path / "outputs"
    image_dir = data_dir / "images" / "train"
    label_dir = data_dir / "labels" / "train"
    prediction_dir = outputs_dir / "predictions"
    split_dir = outputs_dir / "splits"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    image_path = image_dir / "sample.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    (label_dir / "sample.txt").write_text("24 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (prediction_dir / "sample.txt").write_text("24 0.5 0.5 0.2 0.2 0.2\n", encoding="utf-8")
    (split_dir / "val.txt").write_text(f"{image_path.resolve().as_posix()}\n", encoding="utf-8")
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "demo.yaml"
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
                "conf: 0.5",
                "visualize_limit: 3",
                "split_strategy: stratified_groups",
                "required_val_groups: [ship, aircraft, vehicle]",
                "min_val_instances_per_group: 3",
                "min_train_instances_per_group: 3",
                "thresholds: [0.001, 0.01, 0.1]",
                "class_groups:",
                "  ship: [0, 1]",
                "  aircraft: [2]",
                "  vehicle: [24]",
            ]
        ),
        encoding="utf-8",
    )

    summary = evaluate_predictions(config_path)

    assert summary["overall"]["tp"] == 0
    assert summary["overall"]["fp"] == 0
    assert summary["overall"]["fn"] == 1
