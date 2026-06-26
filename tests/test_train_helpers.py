from pathlib import Path

import pytest

from src.train import dataset_yaml_for_outputs


def test_dataset_yaml_for_outputs_prefers_experiment_dataset_yaml(tmp_path: Path):
    outputs_dir = tmp_path / "outputs" / "vehicle_boost"
    outputs_dir.mkdir(parents=True)
    dataset_yaml = outputs_dir / "dataset.yaml"
    legacy_yaml = outputs_dir / "dataset_demo.yaml"
    dataset_yaml.write_text("path: data\n", encoding="utf-8")
    legacy_yaml.write_text("path: legacy\n", encoding="utf-8")

    assert dataset_yaml_for_outputs(outputs_dir) == dataset_yaml


def test_dataset_yaml_for_outputs_falls_back_to_legacy_name(tmp_path: Path):
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    legacy_yaml = outputs_dir / "dataset_demo.yaml"
    legacy_yaml.write_text("path: data\n", encoding="utf-8")

    assert dataset_yaml_for_outputs(outputs_dir) == legacy_yaml


def test_dataset_yaml_for_outputs_reports_missing_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Prepared dataset YAML not found"):
        dataset_yaml_for_outputs(tmp_path / "missing")
