from pathlib import Path

from PIL import Image

from src.visualize import draw_sample
from src.yolo_io import Detection


def test_draw_sample_writes_image(tmp_path: Path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 80), "white").save(image_path)
    output_path = tmp_path / "viz.jpg"

    draw_sample(
        image_path=image_path,
        output_path=output_path,
        ground_truth=[Detection(0, 0.5, 0.5, 0.4, 0.4)],
        predictions=[Detection(0, 0.5, 0.5, 0.3, 0.3, 0.8)],
    )

    assert output_path.exists()
    assert Image.open(output_path).size == (100, 80)
