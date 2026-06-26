from pathlib import Path

from src.config import DemoConfig
from src.infer import (
    clear_prediction_dir,
    detections_from_result,
    prediction_path_for_image,
    resolve_weights,
    weights_for_config,
)


class _FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class _FakeBoxes:
    cls = _FakeTensor([24.0, 5.0])
    conf = _FakeTensor([0.91, 0.42])
    xywhn = _FakeTensor([[0.5, 0.5, 0.2, 0.1], [0.25, 0.75, 0.1, 0.2]])


class _FakeResult:
    boxes = _FakeBoxes()


def _config_for_weights(tmp_path: Path, run_name: str = "vehicle_boost") -> DemoConfig:
    return DemoConfig(
        zip_path=tmp_path / "数据集.zip",
        data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "outputs",
        seed=7,
        train_limit=8,
        val_limit=4,
        val_ratio=0.2,
        model="fallback.pt",
        run_name=run_name,
        imgsz=640,
        epochs=1,
        batch=2,
        device="cpu",
        conf=0.25,
        visualize_limit=3,
        split_strategy="stratified_groups",
        required_val_groups=["ship", "aircraft", "vehicle"],
        min_val_instances_per_group=1,
        min_train_instances_per_group=1,
        thresholds=[0.1],
        class_groups={"ship": [0], "aircraft": [4], "vehicle": [24]},
    )


def test_prediction_path_for_image_uses_stem(tmp_path: Path):
    out = prediction_path_for_image(tmp_path, Path("a/b/c/sample.jpg"))
    assert out == tmp_path / "sample.txt"


def test_resolve_weights_prefers_trained_best(tmp_path: Path):
    run_dir = tmp_path / "runs" / "detect" / "demo"
    best = run_dir / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")

    assert resolve_weights(run_dir, "fallback.pt") == best


def test_resolve_weights_finds_nested_ultralytics_best(tmp_path: Path):
    run_root = tmp_path / "runs" / "detect"
    nested = run_root / "runs" / "detect" / "demo" / "weights" / "best.pt"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"weights")

    assert resolve_weights(run_root, "fallback.pt") == nested


def test_resolve_weights_falls_back_to_model_name(tmp_path: Path):
    assert resolve_weights(tmp_path / "missing", "yolov8n.pt") == "yolov8n.pt"


def test_weights_for_config_uses_named_run_directory(tmp_path: Path, monkeypatch):
    boost_best = tmp_path / "runs" / "detect" / "vehicle_boost" / "weights" / "best.pt"
    boost_best.parent.mkdir(parents=True)
    boost_best.write_bytes(b"boost")
    monkeypatch.chdir(tmp_path)

    assert weights_for_config(_config_for_weights(tmp_path)) == boost_best


def test_detections_from_result_exports_normalized_predictions():
    detections = detections_from_result(_FakeResult())

    assert len(detections) == 2
    assert detections[0].cls == 24
    assert detections[0].confidence == 0.91
    assert detections[1].cls == 5
    assert detections[1].x == 0.25


def test_clear_prediction_dir_removes_stale_text_files_only(tmp_path: Path):
    stale = tmp_path / "stale.txt"
    keep = tmp_path / "notes.md"
    stale.write_text("old prediction\n", encoding="utf-8")
    keep.write_text("keep me\n", encoding="utf-8")

    clear_prediction_dir(tmp_path)

    assert not stale.exists()
    assert keep.exists()
