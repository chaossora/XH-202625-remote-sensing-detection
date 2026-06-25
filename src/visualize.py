from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.evaluate import label_path_for_image
from src.infer import load_image_list, prediction_path_for_image
from src.yolo_io import Detection, read_yolo_file, xywhn_to_xyxy


def _draw_detections(
    draw: ImageDraw.ImageDraw,
    detections: list[Detection],
    width: int,
    height: int,
    color: str,
    prefix: str,
) -> None:
    for detection in detections:
        x1, y1, x2, y2 = xywhn_to_xyxy(
            detection.x,
            detection.y,
            detection.w,
            detection.h,
            width=width,
            height=height,
        )
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{prefix}{detection.cls}"
        if prefix == "P":
            label = f"{label} {detection.confidence:.2f}"
        draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)


def draw_sample(
    image_path: Path,
    output_path: Path,
    ground_truth: list[Detection],
    predictions: list[Detection],
) -> None:
    with Image.open(image_path) as image:
        canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    _draw_detections(draw, ground_truth, width, height, color="lime", prefix="G")
    _draw_detections(draw, predictions, width, height, color="red", prefix="P")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def visualize(config_path: str | Path) -> int:
    config = load_config(config_path)
    val_list = config.outputs_dir / "splits" / "val.txt"
    predictions_dir = config.outputs_dir / "predictions"
    visualizations_dir = ensure_dir(config.outputs_dir / "visualizations")
    images = load_image_list(val_list)[: config.visualize_limit]

    for image_path in images:
        ground_truth = read_yolo_file(label_path_for_image(image_path), has_confidence=False)
        predictions = read_yolo_file(
            prediction_path_for_image(predictions_dir, image_path),
            has_confidence=True,
        )
        draw_sample(
            image_path=image_path,
            output_path=visualizations_dir / f"{image_path.stem}.jpg",
            ground_truth=ground_truth,
            predictions=predictions,
        )
    return len(images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize validation detections.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    args = parser.parse_args()

    count = visualize(args.config)
    print(f"visualized_images={count}")


if __name__ == "__main__":
    main()
