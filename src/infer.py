from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DemoConfig, ensure_dir, load_config
from src.yolo_io import Detection, write_yolo_predictions


def resolve_weights(run_dir: Path, fallback_model: str) -> Path | str:
    candidates = [
        run_dir / "weights" / "best.pt",
        run_dir / "demo" / "weights" / "best.pt",
    ]
    candidates.extend(run_dir.rglob("weights/best.pt") if run_dir.exists() else [])
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return fallback_model
    return max(existing, key=lambda path: path.stat().st_mtime)


def prediction_path_for_image(predictions_dir: Path, image_path: Path) -> Path:
    return predictions_dir / f"{image_path.stem}.txt"


def clear_prediction_dir(predictions_dir: Path) -> None:
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for path in predictions_dir.glob("*.txt"):
        path.unlink()


def load_image_list(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Image list not found: {path}")
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def weights_for_config(config: DemoConfig) -> Path | str:
    return resolve_weights((Path("runs") / "detect" / config.run_name).resolve(), config.model)


def detections_from_result(result: object) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    class_values = boxes.cls.cpu().tolist()
    confidence_values = boxes.conf.cpu().tolist()
    xywhn_values = boxes.xywhn.cpu().tolist()
    detections: list[Detection] = []
    for cls, confidence, xywhn in zip(class_values, confidence_values, xywhn_values):
        x, y, w, h = xywhn
        detections.append(
            Detection(
                cls=int(cls),
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                confidence=float(confidence),
            )
        )
    return detections


def run_inference(config_path: str | Path) -> int:
    config = load_config(config_path)
    val_list = config.outputs_dir / "splits" / "val.txt"
    images = load_image_list(val_list)
    predictions_dir = ensure_dir(config.outputs_dir / "predictions")
    clear_prediction_dir(predictions_dir)
    weights = weights_for_config(config)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(
        source=[str(path) for path in images],
        imgsz=config.imgsz,
        conf=config.conf,
        device=config.device,
        save=False,
        verbose=False,
    )
    count = 0
    for image_path, result in zip(images, results):
        write_yolo_predictions(
            prediction_path_for_image(predictions_dir, image_path),
            detections_from_result(result),
        )
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO inference for the demo validation split.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    args = parser.parse_args()

    count = run_inference(args.config)
    print(f"predicted_images={count}")


if __name__ == "__main__":
    main()
