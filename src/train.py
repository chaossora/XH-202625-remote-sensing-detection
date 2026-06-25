from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.infer import resolve_weights


def train_model(config_path: str | Path) -> Path:
    config = load_config(config_path)
    dataset_yaml = config.outputs_dir / "dataset_demo.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {dataset_yaml}")

    from ultralytics import YOLO

    model = YOLO(config.model)
    project_dir = (Path.cwd() / "runs" / "detect").resolve()
    model.train(
        data=str(dataset_yaml),
        imgsz=config.imgsz,
        epochs=config.epochs,
        batch=config.batch,
        device=config.device,
        project=str(project_dir),
        name="demo",
        exist_ok=True,
    )
    weights = resolve_weights(project_dir, config.model)
    return Path(weights) if isinstance(weights, str) else weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight YOLO demo model.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    args = parser.parse_args()

    best_weights = train_model(args.config)
    print(f"best_weights={best_weights}")


if __name__ == "__main__":
    main()
