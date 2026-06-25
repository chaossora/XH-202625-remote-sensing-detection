from pathlib import Path

from PIL import Image

from src.search_group_thresholds import rank_rows, search_group_thresholds, threshold_combinations


def test_threshold_combinations_returns_cartesian_product():
    combos = threshold_combinations(
        ship_thresholds=[0.1, 0.2],
        aircraft_thresholds=[0.3],
        vehicle_thresholds=[0.001, 0.01],
    )

    assert combos == [
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.1, "aircraft": 0.3, "vehicle": 0.01},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.001},
        {"ship": 0.2, "aircraft": 0.3, "vehicle": 0.01},
    ]


def test_rank_rows_prefers_low_fdr_above_recall_floor():
    rows = [
        {"overall_recall": 0.95, "overall_fdr": 0.40},
        {"overall_recall": 0.89, "overall_fdr": 0.05},
        {"overall_recall": 0.91, "overall_fdr": 0.20},
    ]

    ranked = rank_rows(rows, minimum_recall=0.90)

    assert ranked[0]["overall_recall"] == 0.91
    assert ranked[0]["overall_fdr"] == 0.20
    assert ranked[1]["overall_recall"] == 0.95
    assert ranked[2]["overall_recall"] == 0.89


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


def test_search_group_thresholds_writes_ranked_outputs(tmp_path: Path):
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

    ship_image = image_dir / "ship.jpg"
    vehicle_image = image_dir / "vehicle.jpg"
    Image.new("RGB", (100, 100), "white").save(ship_image)
    Image.new("RGB", (100, 100), "white").save(vehicle_image)
    (label_dir / "ship.txt").write_text("0 0.25 0.5 0.2 0.2\n", encoding="utf-8")
    (label_dir / "vehicle.txt").write_text("24 0.75 0.5 0.2 0.2\n", encoding="utf-8")
    (prediction_dir / "ship.txt").write_text("0 0.25 0.5 0.2 0.2 0.6\n", encoding="utf-8")
    (prediction_dir / "vehicle.txt").write_text("24 0.75 0.5 0.2 0.2 0.2\n", encoding="utf-8")
    (split_dir / "val.txt").write_text(
        "\n".join([ship_image.resolve().as_posix(), vehicle_image.resolve().as_posix()]) + "\n",
        encoding="utf-8",
    )
    config_path = config_dir / "demo.yaml"
    _write_config(config_path)

    rows = search_group_thresholds(
        config_path,
        ship_thresholds=[0.5],
        aircraft_thresholds=[0.5],
        vehicle_thresholds=[0.1, 0.5],
    )

    assert len(rows) == 2
    assert rows[0]["vehicle_threshold"] == 0.1
    assert rows[0]["overall_tp"] == 2
    assert rows[0]["overall_recall"] == 1.0
    assert rows[1]["vehicle_threshold"] == 0.5
    assert rows[1]["overall_tp"] == 1
    assert rows[1]["overall_fn"] == 1
    assert (outputs_dir / "metrics" / "group_threshold_search.json").exists()
    assert (outputs_dir / "metrics" / "group_threshold_search.csv").exists()
