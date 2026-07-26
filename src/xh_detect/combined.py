from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from ultralytics import YOLO

from xh_detect.models.mksnet_lite import MKSNetLiteBlock
from xh_detect.models.ultralytics import register_custom_modules
from xh_detect.training import train_model

B90_CHECKPOINT_SHA256 = "f0b8c2dcf439437035d1f7afc2211443d411593a02a7f4ce9f5d6e5ad1423b17"
MKSNET_LITE_LAYER_COUNT = 26
MKSNET_LITE_BLOCK_INDICES = (17, 21)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class MKSNetGCDCheckpointInfo:
    checkpoint: Path
    sha256: str
    layers: int
    mks_blocks: tuple[int, ...]
    classes: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_mksnet_lite_checkpoint(
    checkpoint: Path,
    *,
    expected_sha256: str | None = None,
) -> MKSNetGCDCheckpointInfo:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"MKSNet-Lite checkpoint does not exist: {checkpoint}")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not SHA256_PATTERN.fullmatch(
            expected_sha256.lower()
        ):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
        expected_sha256 = expected_sha256.lower()

    actual_sha256 = _sha256(checkpoint)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            "MKSNet-Lite checkpoint SHA256 mismatch: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    register_custom_modules()
    detector = YOLO(str(checkpoint))
    layers = getattr(getattr(detector, "model", None), "model", None)
    if not isinstance(layers, (torch.nn.ModuleList, torch.nn.Sequential)):
        raise ValueError("checkpoint does not contain an Ultralytics layer sequence")
    if len(layers) != MKSNET_LITE_LAYER_COUNT:
        raise ValueError(
            "checkpoint is not the expected MKSNet-Lite architecture: "
            f"expected {MKSNET_LITE_LAYER_COUNT} layers, got {len(layers)}"
        )
    for index in MKSNET_LITE_BLOCK_INDICES:
        if not isinstance(layers[index], MKSNetLiteBlock):
            raise ValueError(f"checkpoint layer {index} is not MKSNetLiteBlock")

    classes = getattr(detector.model, "nc", None)
    if isinstance(classes, bool) or not isinstance(classes, int):
        names = getattr(detector.model, "names", {})
        classes = len(names) if isinstance(names, dict) else 0
    if classes != 25:
        raise ValueError(f"checkpoint must define 25 XH25 classes, got {classes}")

    return MKSNetGCDCheckpointInfo(
        checkpoint=checkpoint,
        sha256=actual_sha256,
        layers=len(layers),
        mks_blocks=MKSNET_LITE_BLOCK_INDICES,
        classes=classes,
    )


def train_mksnet_gcd_combined(
    dataset_yaml: Path,
    base_checkpoint: Path,
    *,
    expected_sha256: str = B90_CHECKPOINT_SHA256,
    epochs: int = 10,
    image_size: int = 1024,
    device: str = "0",
    batch: int = 8,
    workers: int = 4,
    project: str = "runs/train",
    name: str = "xh25-b90-mksnet-gcd-blend025",
    seed: int = 42,
    assignment_weight: float = 0.25,
    learning_rate: float = 0.00001,
    freeze: int = 17,
) -> MKSNetGCDCheckpointInfo:
    info = inspect_mksnet_lite_checkpoint(
        base_checkpoint,
        expected_sha256=expected_sha256,
    )
    train_model(
        str(dataset_yaml),
        str(info.checkpoint),
        epochs,
        image_size,
        device,
        batch=batch,
        workers=workers,
        amp=False,
        project=project,
        name=name,
        resume=False,
        seed=seed,
        gcd_loss=True,
        gcd_assignment=True,
        gcd_assignment_weight=assignment_weight,
        optimizer="AdamW",
        learning_rate=learning_rate,
        freeze=freeze,
        save_period=1,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0,
    )
    return info
