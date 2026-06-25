from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    cls: int
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0


def xywhn_to_xyxy(
    x: float,
    y: float,
    w: float,
    h: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    box_w = w * width
    box_h = h * height
    cx = x * width
    cy = y * height
    return (cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2)


def xyxy_to_xywhn(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    cx = x1 + box_w / 2
    cy = y1 + box_h / 2
    return (cx / width, cy / height, box_w / width, box_h / height)


def iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return 0.0 if union <= 0 else intersection / union


def read_yolo_file(path: Path, has_confidence: bool) -> list[Detection]:
    if not path.exists():
        return []

    detections: list[Detection] = []
    expected = 6 if has_confidence else 5
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != expected:
            raise ValueError(f"{path}:{line_number} expected {expected} fields, got {len(parts)}")
        cls, x, y, w, h = parts[:5]
        confidence = parts[5] if has_confidence else "1.0"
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


def write_yolo_predictions(path: Path, detections: list[Detection]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{d.cls} {d.x:.6f} {d.y:.6f} {d.w:.6f} {d.h:.6f} {d.confidence:.6f}"
        for d in detections
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def class_group(cls: int) -> str:
    if 0 <= cls <= 3:
        return "ship"
    if 4 <= cls <= 23:
        return "aircraft"
    if cls == 24:
        return "vehicle"
    return "unknown"
