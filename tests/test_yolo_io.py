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
