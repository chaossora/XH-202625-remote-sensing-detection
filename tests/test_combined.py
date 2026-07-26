from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from torch import nn

from xh_detect.combined import (
    MKSNET_LITE_BLOCK_INDICES,
    MKSNetGCDCheckpointInfo,
    get_mksnet_gcd_joint_variant,
    inspect_mksnet_lite_checkpoint,
    train_mksnet_gcd_combined,
    train_mksnet_gcd_joint,
)
from xh_detect.config import PipelineConfig
from xh_detect.models.mksnet_lite import MKSNetLiteBlock
from xh_detect.same_weight_multiscale import load_same_weight_multiscale_policy
from xh_detect.taxonomy import get_taxonomy


class _FakeDetectorModel:
    def __init__(self, layers: nn.ModuleList, classes: int = 25) -> None:
        self.model = layers
        self.nc = classes


class _FakeYOLO:
    layers: nn.ModuleList
    classes: int = 25

    def __init__(self, path: str) -> None:
        self.path = path
        self.model = _FakeDetectorModel(self.layers, self.classes)


def _mks_layers() -> nn.ModuleList:
    layers = nn.ModuleList([nn.Identity() for _ in range(26)])
    for index in MKSNET_LITE_BLOCK_INDICES:
        layers[index] = MKSNetLiteBlock(4)
    return layers


@patch("xh_detect.combined.register_custom_modules")
@patch("xh_detect.combined.YOLO", _FakeYOLO)
def test_inspect_mksnet_lite_checkpoint_verifies_hash_and_architecture(
    register_custom_modules: Mock,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "b90.pt"
    checkpoint.write_bytes(b"b90-mksnet")
    expected_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    _FakeYOLO.layers = _mks_layers()

    result = inspect_mksnet_lite_checkpoint(
        checkpoint,
        expected_sha256=expected_sha256,
    )

    register_custom_modules.assert_called_once_with()
    assert result.checkpoint == checkpoint.resolve()
    assert result.sha256 == expected_sha256
    assert result.layers == 26
    assert result.mks_blocks == (17, 21)
    assert result.classes == 25


@patch("xh_detect.combined.register_custom_modules")
@patch("xh_detect.combined.YOLO", _FakeYOLO)
def test_inspect_mksnet_lite_checkpoint_rejects_plain_yolo26(
    register_custom_modules: Mock,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "plain.pt"
    checkpoint.write_bytes(b"plain-yolo")
    _FakeYOLO.layers = nn.ModuleList([nn.Identity() for _ in range(24)])

    with pytest.raises(ValueError, match="expected MKSNet-Lite architecture"):
        inspect_mksnet_lite_checkpoint(checkpoint)

    register_custom_modules.assert_called_once_with()


@patch("xh_detect.combined.YOLO")
def test_inspect_mksnet_lite_checkpoint_rejects_wrong_hash(
    yolo_class: Mock,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "wrong.pt"
    checkpoint.write_bytes(b"wrong")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        inspect_mksnet_lite_checkpoint(checkpoint, expected_sha256="0" * 64)

    yolo_class.assert_not_called()


@patch("xh_detect.combined.train_model")
@patch("xh_detect.combined.inspect_mksnet_lite_checkpoint")
def test_train_mksnet_gcd_combined_enforces_full_recipe(
    inspect_checkpoint: Mock,
    train_model: Mock,
    tmp_path: Path,
) -> None:
    checkpoint = (tmp_path / "b90.pt").resolve()
    info = MKSNetGCDCheckpointInfo(
        checkpoint=checkpoint,
        sha256="a" * 64,
        layers=26,
        mks_blocks=(17, 21),
        classes=25,
    )
    inspect_checkpoint.return_value = info

    result = train_mksnet_gcd_combined(
        tmp_path / "dataset.yaml",
        checkpoint,
        expected_sha256="a" * 64,
        assignment_weight=0.25,
    )

    assert result is info
    inspect_checkpoint.assert_called_once_with(checkpoint, expected_sha256="a" * 64)
    train_model.assert_called_once_with(
        str(tmp_path / "dataset.yaml"),
        str(checkpoint),
        10,
        1024,
        "0",
        batch=8,
        workers=4,
        amp=False,
        project="runs/train",
        name="xh25-b90-mksnet-gcd-blend025",
        resume=False,
        seed=42,
        gcd_loss=True,
        gcd_assignment=True,
        gcd_assignment_weight=0.25,
        optimizer="AdamW",
        learning_rate=0.00001,
        freeze=17,
        save_period=1,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0,
    )


@pytest.mark.parametrize(
    ("variant", "gcd_loss", "gcd_assignment", "assignment_weight"),
    [
        ("baseline", False, False, 1.0),
        ("loss", True, False, 1.0),
        ("blend025", True, True, 0.25),
        ("full", True, True, 1.0),
    ],
)
def test_joint_variants_define_matched_ablation(
    variant: str,
    gcd_loss: bool,
    gcd_assignment: bool,
    assignment_weight: float,
) -> None:
    recipe = get_mksnet_gcd_joint_variant(variant)

    assert recipe.gcd_loss is gcd_loss
    assert recipe.gcd_assignment is gcd_assignment
    assert recipe.assignment_weight == assignment_weight


@patch("xh_detect.combined.train_model")
@patch("xh_detect.combined.inspect_mksnet_lite_checkpoint")
def test_train_mksnet_gcd_joint_trains_all_layers_from_verified_common_seed(
    inspect_checkpoint: Mock,
    train_model: Mock,
    tmp_path: Path,
) -> None:
    checkpoint = (tmp_path / "joint-seed.pt").resolve()
    info = MKSNetGCDCheckpointInfo(
        checkpoint=checkpoint,
        sha256="b" * 64,
        layers=26,
        mks_blocks=(17, 21),
        classes=25,
    )
    inspect_checkpoint.return_value = info

    result = train_mksnet_gcd_joint(
        tmp_path / "dataset.yaml",
        checkpoint,
        expected_sha256="b" * 64,
        variant="blend025",
    )

    assert result.initial is info
    assert result.variant.name == "blend025"
    inspect_checkpoint.assert_called_once_with(
        checkpoint,
        expected_sha256="b" * 64,
    )
    train_model.assert_called_once_with(
        str(tmp_path / "dataset.yaml"),
        str(checkpoint),
        80,
        1024,
        "0",
        batch=8,
        workers=4,
        amp=False,
        project="runs/train",
        name="xh25-mksnet-gcd-joint-blend025-s42",
        resume=False,
        seed=42,
        gcd_loss=True,
        gcd_assignment=True,
        gcd_assignment_weight=0.25,
        optimizer="auto",
        learning_rate=0.01,
        save_period=1,
        warmup_epochs=3.0,
        warmup_bias_lr=0.1,
    )
    assert "freeze" not in train_model.call_args.kwargs


@patch("xh_detect.combined.train_model")
@patch("xh_detect.combined.inspect_mksnet_lite_checkpoint")
def test_train_mksnet_gcd_joint_rejects_unknown_variant_before_loading_checkpoint(
    inspect_checkpoint: Mock,
    train_model: Mock,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="baseline, loss, blend025, full"):
        train_mksnet_gcd_joint(
            tmp_path / "dataset.yaml",
            tmp_path / "joint-seed.pt",
            expected_sha256="b" * 64,
            variant="unknown",
        )

    inspect_checkpoint.assert_not_called()
    train_model.assert_not_called()


@pytest.mark.parametrize("size", [1024, 1280, 1536])
def test_combined_multiscale_configs_share_one_checkpoint(size: int) -> None:
    config = PipelineConfig.from_yaml(Path(f"configs/xh25-mksnet-gcd-combined-{size}.yaml"))

    assert config.model_path == "outputs/xh25/mksnet-gcd-combined/final/best.pt"
    assert config.image_size == size
    assert set(config.class_thresholds) == set(range(25))
    assert set(config.class_thresholds.values()) == {0.01}


def test_combined_fusion_seed_defines_complete_xh25_policy() -> None:
    policy = load_same_weight_multiscale_policy(
        Path("configs/xh25-mksnet-gcd-combined-fusion-seed.yaml")
    )

    assert set(policy.class_thresholds) == set(get_taxonomy("xh25").valid_ids)
    assert policy.aircraft_supplement_threshold == 0.75
    assert policy.ship_supplement_threshold == 0.56
    assert policy.vehicle_score_ceiling == 0.21
