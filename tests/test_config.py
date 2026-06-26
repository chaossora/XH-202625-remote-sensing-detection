from pathlib import Path

from src.config import load_config


def test_load_config_resolves_relative_paths(tmp_path: Path):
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
                "conf: 0.25",
                "visualize_limit: 3",
                "split_strategy: stratified_groups",
                "required_val_groups: [ship, aircraft, vehicle]",
                "min_val_instances_per_group: 3",
                "min_train_instances_per_group: 2",
                "thresholds: [0.001, 0.01, 0.1]",
                "class_groups:",
                "  ship: [0, 1]",
                "  aircraft: [2]",
                "  vehicle: [3]",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.zip_path == tmp_path / "数据集.zip"
    assert config.data_dir == tmp_path / "data"
    assert config.outputs_dir == tmp_path / "outputs"
    assert config.seed == 7
    assert config.run_name == "demo"
    assert config.class_groups["ship"] == [0, 1]
    assert config.split_strategy == "stratified_groups"
    assert config.required_val_groups == ["ship", "aircraft", "vehicle"]
    assert config.min_val_instances_per_group == 3
    assert config.min_train_instances_per_group == 2
    assert config.thresholds == [0.001, 0.01, 0.1]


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


def test_baseline_config_loads():
    config = load_config("configs/baseline.yaml")

    assert config.train_limit == 1200
    assert config.val_limit == 240
    assert config.epochs == 20
    assert config.batch == 8
    assert config.imgsz == 640
    assert config.conf == 0.001
    assert config.split_strategy == "stratified_groups"
    assert config.required_val_groups == ["ship", "aircraft", "vehicle"]
    assert config.min_val_instances_per_group == 3
    assert config.min_train_instances_per_group == 3


def test_vehicle_boost_config_loads():
    config = load_config("configs/vehicle_boost.yaml")

    assert config.outputs_dir == Path("outputs/vehicle_boost").resolve()
    assert config.run_name == "vehicle_boost"
    assert config.imgsz == 768
    assert config.epochs == 30
    assert config.device == "0"
