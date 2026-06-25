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


def test_evaluate_image_filters_predictions_below_min_confidence():
    gt = [Detection(24, 0.5, 0.5, 0.2, 0.2)]
    preds = [Detection(24, 0.5, 0.5, 0.2, 0.2, 0.2)]

    counts = evaluate_image(gt, preds, width=100, height=100, min_confidence=0.5)

    assert counts["overall"].tp == 0
    assert counts["overall"].fp == 0
    assert counts["overall"].fn == 1
