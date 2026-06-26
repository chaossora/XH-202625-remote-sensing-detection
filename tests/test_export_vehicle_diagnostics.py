import csv
import json
from pathlib import Path

from PIL import Image

from src.export_vehicle_diagnostics import MANIFEST_FIELDNAMES, export_vehicle_diagnostics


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


def _write_vehicle_fixture(tmp_path: Path) -> tuple[Path, Path]:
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
    return config_path, outputs_dir


def test_export_vehicle_diagnostics_writes_manifest_and_images(tmp_path: Path):
    config_path, outputs_dir = _write_vehicle_fixture(tmp_path)

    counts = export_vehicle_diagnostics(
        config_path,
        output_dir=outputs_dir / "diagnostics" / "vehicle",
        group_thresholds={"ship": 0.5, "aircraft": 0.5, "vehicle": 0.1},
    )

    manifest_json = outputs_dir / "diagnostics" / "vehicle" / "manifest.json"
    manifest_csv = outputs_dir / "diagnostics" / "vehicle" / "manifest.csv"
    rows = json.loads(manifest_json.read_text(encoding="utf-8"))
    with manifest_csv.open(encoding="utf-8") as file:
        csv_reader = csv.DictReader(file)
        csv_rows = list(csv_reader)

    assert counts == {"true_positive": 1, "false_positive": 1, "false_negative": 1}
    assert [row["case_type"] for row in rows] == [
        "true_positive",
        "false_positive",
        "false_negative",
    ]
    assert all(list(row) == MANIFEST_FIELDNAMES for row in rows)
    assert csv_reader.fieldnames == MANIFEST_FIELDNAMES
    assert len(csv_rows) == 3
    tp_row, fp_row, fn_row = rows
    assert tp_row["gt_class"] == 24
    assert tp_row["pred_class"] == 24
    assert tp_row["confidence"] == 0.90
    assert tp_row["iou"] is not None
    assert tp_row["x_center"] == 0.25
    assert tp_row["y_center"] == 0.5
    assert tp_row["width"] == 0.2
    assert tp_row["height"] == 0.2
    assert fp_row["gt_class"] is None
    assert fp_row["pred_class"] == 24
    assert fp_row["confidence"] == 0.80
    assert fp_row["iou"] is None
    assert fp_row["x_center"] == 0.50
    assert fp_row["y_center"] == 0.5
    assert fp_row["width"] == 0.1
    assert fp_row["height"] == 0.1
    assert fn_row["gt_class"] == 24
    assert fn_row["pred_class"] is None
    assert fn_row["confidence"] is None
    assert fn_row["iou"] is None
    assert fn_row["x_center"] == 0.75
    assert fn_row["y_center"] == 0.5
    assert fn_row["width"] == 0.2
    assert fn_row["height"] == 0.2
    for row in rows:
        output_image = Path(row["output_image"])
        assert output_image.exists()
        assert output_image.suffix == ".jpg"


def test_export_vehicle_diagnostics_uses_explicit_thresholds_without_metrics(tmp_path: Path):
    config_path, outputs_dir = _write_vehicle_fixture(tmp_path)
    assert not (outputs_dir / "metrics" / "group_threshold_search.json").exists()

    counts = export_vehicle_diagnostics(
        config_path,
        output_dir=outputs_dir / "diagnostics" / "vehicle",
        ship_threshold=0.5,
        aircraft_threshold=0.5,
        vehicle_threshold=0.1,
    )

    assert counts == {"true_positive": 1, "false_positive": 1, "false_negative": 1}
