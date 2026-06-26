import json
from pathlib import Path

import yaml

from src.prepare_data import ImageLabelPair, Split
from src.prepare_vehicle_boost import (
    build_boosted_train_pairs,
    vehicle_positive_pairs,
    write_vehicle_boost_outputs,
)


def _pair(tmp_path: Path, stem: str, label_text: str) -> ImageLabelPair:
    image = tmp_path / "data" / "images" / "train" / f"{stem}.jpg"
    label = tmp_path / "data" / "labels" / "train" / f"{stem}.txt"
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"jpg")
    label.write_text(label_text, encoding="utf-8")
    return ImageLabelPair(image=image, label=label)


def test_build_boosted_train_pairs_repeats_vehicle_positive_pairs(tmp_path: Path):
    ship = _pair(tmp_path, "ship", "0 0.5 0.5 0.1 0.1\n")
    vehicle = _pair(tmp_path, "vehicle", "24 0.5 0.5 0.1 0.1\n")
    mixed = _pair(tmp_path, "mixed", "4 0.5 0.5 0.1 0.1\n24 0.4 0.4 0.1 0.1\n")

    boosted = build_boosted_train_pairs([ship, vehicle, mixed], repeat_factor=4)

    assert boosted.count(ship) == 1
    assert boosted.count(vehicle) == 4
    assert boosted.count(mixed) == 4
    assert vehicle_positive_pairs([ship, vehicle, mixed]) == [vehicle, mixed]


def test_write_vehicle_boost_outputs_preserves_validation_and_writes_summary(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "dataset.yaml").write_text("nc: 25\nnames: {0: ship, 24: vehicle}\n", encoding="utf-8")
    ship = _pair(tmp_path, "ship", "0 0.5 0.5 0.1 0.1\n")
    vehicle = _pair(tmp_path, "vehicle", "24 0.5 0.5 0.1 0.1\n")
    val_vehicle = _pair(tmp_path, "val_vehicle", "24 0.3 0.3 0.1 0.1\n")
    split = Split(train=[ship, vehicle], val=[val_vehicle])
    outputs_dir = tmp_path / "outputs" / "vehicle_boost"

    written = write_vehicle_boost_outputs(
        split=split,
        outputs_dir=outputs_dir,
        data_dir=data_dir,
        repeat_factor=3,
    )

    train_lines = (outputs_dir / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    val_lines = (outputs_dir / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
    summary = json.loads((outputs_dir / "splits" / "summary.json").read_text(encoding="utf-8"))
    dataset_yaml = yaml.safe_load((outputs_dir / "dataset.yaml").read_text(encoding="utf-8"))

    assert len(train_lines) == 4
    assert train_lines.count(vehicle.image.resolve().as_posix()) == 3
    assert val_lines == [val_vehicle.image.resolve().as_posix()]
    assert summary["repeat_factor"] == 3
    assert summary["unique_train_images"] == 2
    assert summary["vehicle_positive_unique_train_images"] == 1
    assert summary["train_lines"] == 4
    assert dataset_yaml["train"] == written["train"].resolve().as_posix()
    assert dataset_yaml["val"] == written["val"].resolve().as_posix()
