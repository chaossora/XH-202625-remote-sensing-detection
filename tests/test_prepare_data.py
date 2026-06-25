from pathlib import Path

import pytest

from src.prepare_data import (
    ImageLabelPair,
    class_counts,
    competition_group_counts,
    create_split,
    create_stratified_split,
    discover_pairs,
    groups_for_pair,
)


def test_discover_pairs_matches_images_and_labels(tmp_path: Path):
    root = tmp_path / "data"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "dataset.yaml").write_text("names: {0: HM}\n", encoding="utf-8")
    (root / "images" / "train" / "a.jpg").write_bytes(b"jpg")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    pairs = discover_pairs(root)

    assert pairs == [ImageLabelPair(image=root / "images" / "train" / "a.jpg", label=root / "labels" / "train" / "a.txt")]


def test_discover_pairs_fails_on_missing_label(tmp_path: Path):
    root = tmp_path / "data"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "dataset.yaml").write_text("names: {0: HM}\n", encoding="utf-8")
    (root / "images" / "train" / "a.jpg").write_bytes(b"jpg")

    with pytest.raises(ValueError, match="missing labels"):
        discover_pairs(root)


def test_create_split_is_deterministic():
    pairs = [ImageLabelPair(Path(f"img_{i}.jpg"), Path(f"img_{i}.txt")) for i in range(20)]

    first = create_split(pairs, seed=7, train_limit=8, val_limit=4, val_ratio=0.2)
    second = create_split(pairs, seed=7, train_limit=8, val_limit=4, val_ratio=0.2)

    assert first == second
    assert len(first.train) == 8
    assert len(first.val) == 4
    assert set(first.train).isdisjoint(first.val)


def test_class_counts_reads_all_labels(tmp_path: Path):
    label_a = tmp_path / "a.txt"
    label_b = tmp_path / "b.txt"
    label_a.write_text("0 0.5 0.5 0.1 0.1\n24 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    label_b.write_text("24 0.4 0.4 0.2 0.2\n", encoding="utf-8")
    pairs = [ImageLabelPair(Path("a.jpg"), label_a), ImageLabelPair(Path("b.jpg"), label_b)]

    assert class_counts(pairs) == {0: 1, 24: 2}


def test_groups_for_pair_detects_competition_groups(tmp_path: Path):
    label = tmp_path / "mixed.txt"
    label.write_text(
        "0 0.5 0.5 0.1 0.1\n4 0.5 0.5 0.1 0.1\n24 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    pair = ImageLabelPair(Path("mixed.jpg"), label)

    assert groups_for_pair(pair) == {"ship", "aircraft", "vehicle"}


def test_competition_group_counts_counts_instances(tmp_path: Path):
    label = tmp_path / "sample.txt"
    label.write_text(
        "0 0.5 0.5 0.1 0.1\n3 0.5 0.5 0.1 0.1\n24 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    pairs = [ImageLabelPair(Path("sample.jpg"), label)]

    assert competition_group_counts(pairs) == {"ship": 2, "aircraft": 0, "vehicle": 1}


def _pair_with_label(tmp_path: Path, stem: str, cls: int) -> ImageLabelPair:
    label = tmp_path / f"{stem}.txt"
    label.write_text(f"{cls} 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    return ImageLabelPair(Path(f"{stem}.jpg"), label)


def test_create_stratified_split_includes_required_groups_in_train_and_val(tmp_path: Path):
    pairs = [
        _pair_with_label(tmp_path, "ship_1", 0),
        _pair_with_label(tmp_path, "ship_2", 2),
        _pair_with_label(tmp_path, "aircraft_1", 4),
        _pair_with_label(tmp_path, "aircraft_2", 5),
        _pair_with_label(tmp_path, "vehicle_1", 24),
        _pair_with_label(tmp_path, "vehicle_2", 24),
        _pair_with_label(tmp_path, "aircraft_3", 6),
        _pair_with_label(tmp_path, "ship_3", 3),
        _pair_with_label(tmp_path, "vehicle_3", 24),
    ]

    split = create_stratified_split(
        pairs,
        seed=11,
        train_limit=3,
        val_limit=3,
        required_groups=["ship", "aircraft", "vehicle"],
        min_val_instances_per_group=1,
        min_train_instances_per_group=1,
    )

    assert competition_group_counts(split.val)["ship"] >= 1
    assert competition_group_counts(split.val)["aircraft"] >= 1
    assert competition_group_counts(split.val)["vehicle"] >= 1
    assert competition_group_counts(split.train)["ship"] >= 1
    assert competition_group_counts(split.train)["aircraft"] >= 1
    assert competition_group_counts(split.train)["vehicle"] >= 1
    assert len(split.val) == 3
    assert len(split.train) == 3
    assert {pair.image for pair in split.train}.isdisjoint({pair.image for pair in split.val})
