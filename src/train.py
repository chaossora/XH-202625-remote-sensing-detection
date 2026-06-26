from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.infer import resolve_weights


def dataset_yaml_for_outputs(outputs_dir: Path) -> Path:
    for filename in ("dataset.yaml", "dataset_demo.yaml"):
        path = outputs_dir / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Prepared dataset YAML not found: {outputs_dir / 'dataset.yaml'} "
        f"or {outputs_dir / 'dataset_demo.yaml'}"
    )


def train_model(config_path: str | Path) -> Path:
    config = load_config(config_path)
    dataset_yaml = dataset_yaml_for_outputs(config.outputs_dir)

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
        name=config.run_name,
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
