from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DemoConfig:
    zip_path: Path
    data_dir: Path
    outputs_dir: Path
    seed: int
    train_limit: int
    val_limit: int
    val_ratio: float
    model: str
    run_name: str
    imgsz: int
    epochs: int
    batch: int
    device: str
    conf: float
    visualize_limit: int
    split_strategy: str
    required_val_groups: list[str]
    min_val_instances_per_group: int
    min_train_instances_per_group: int
    thresholds: list[float]
    class_groups: dict[str, list[int]]


def load_config(path: str | Path) -> DemoConfig:
    config_path = Path(path).resolve()
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base_dir = config_path.parent.parent
    required = [
        "zip_path",
        "data_dir",
        "outputs_dir",
        "seed",
        "train_limit",
        "val_limit",
        "val_ratio",
        "model",
        "imgsz",
        "epochs",
        "batch",
        "device",
        "conf",
        "visualize_limit",
        "split_strategy",
        "required_val_groups",
        "min_val_instances_per_group",
        "min_train_instances_per_group",
        "thresholds",
        "class_groups",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(missing)}")

    def resolve_path(key: str) -> Path:
        value = Path(str(data[key]))
        return value if value.is_absolute() else base_dir / value

    return DemoConfig(
        zip_path=resolve_path("zip_path"),
        data_dir=resolve_path("data_dir"),
        outputs_dir=resolve_path("outputs_dir"),
        seed=int(data["seed"]),
        train_limit=int(data["train_limit"]),
        val_limit=int(data["val_limit"]),
        val_ratio=float(data["val_ratio"]),
        model=str(data["model"]),
        run_name=str(data.get("run_name", "demo")),
        imgsz=int(data["imgsz"]),
        epochs=int(data["epochs"]),
        batch=int(data["batch"]),
        device=str(data["device"]),
        conf=float(data["conf"]),
        visualize_limit=int(data["visualize_limit"]),
        split_strategy=str(data["split_strategy"]),
        required_val_groups=[str(group) for group in data["required_val_groups"]],
        min_val_instances_per_group=int(data["min_val_instances_per_group"]),
        min_train_instances_per_group=int(data["min_train_instances_per_group"]),
        thresholds=[float(threshold) for threshold in data["thresholds"]],
        class_groups={
            str(group): [int(cls) for cls in classes]
            for group, classes in dict(data["class_groups"]).items()
        },
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
