from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DemoConfig, ensure_dir, load_config
from src.yolo_io import class_group

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
COMPETITION_GROUPS = ("ship", "aircraft", "vehicle")


@dataclass(frozen=True, order=True)
class ImageLabelPair:
    image: Path
    label: Path


@dataclass(frozen=True)
class Split:
    train: list[ImageLabelPair]
    val: list[ImageLabelPair]


def extract_zip_if_needed(zip_path: Path, data_dir: Path) -> None:
    dataset_yaml = data_dir / "dataset.yaml"
    if dataset_yaml.exists():
        return
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        if "data/dataset.yaml" not in names:
            raise ValueError(f"{zip_path} does not contain data/dataset.yaml")
        archive.extractall(data_dir.parent)

    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Expected extracted dataset at {dataset_yaml}")


def discover_pairs(data_dir: Path) -> list[ImageLabelPair]:
    dataset_yaml = data_dir / "dataset.yaml"
    images_dir = data_dir / "images" / "train"
    labels_dir = data_dir / "labels" / "train"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {dataset_yaml}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing training image directory: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Missing training label directory: {labels_dir}")

    images = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs: list[ImageLabelPair] = []
    missing_labels: list[Path] = []
    for image in images:
        relative = image.relative_to(images_dir)
        label = (labels_dir / relative).with_suffix(".txt")
        if label.exists():
            pairs.append(ImageLabelPair(image=image, label=label))
        else:
            missing_labels.append(label)

    if missing_labels:
        preview = ", ".join(str(path) for path in missing_labels[:5])
        raise ValueError(f"Found {len(missing_labels)} images with missing labels: {preview}")
    if not pairs:
        raise ValueError(f"No image/label pairs found under {images_dir}")
    return pairs


def create_split(
    pairs: list[ImageLabelPair],
    seed: int,
    train_limit: int,
    val_limit: int,
    val_ratio: float,
) -> Split:
    if not pairs:
        raise ValueError("Cannot split an empty dataset")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    desired_val = max(1, round(len(shuffled) * val_ratio))
    val_count = min(len(shuffled) - 1, val_limit, desired_val)
    if val_count <= 0:
        raise ValueError("Validation split would be empty")
    val = sorted(shuffled[:val_count])
    remaining = shuffled[val_count:]
    train_count = min(len(remaining), train_limit)
    if train_count <= 0:
        raise ValueError("Training split would be empty")
    train = sorted(remaining[:train_count])
    return Split(train=train, val=val)


def create_stratified_split(
    pairs: list[ImageLabelPair],
    seed: int,
    train_limit: int,
    val_limit: int,
    required_groups: list[str],
    min_val_instances_per_group: int,
    min_train_instances_per_group: int,
) -> Split:
    if not pairs:
        raise ValueError("Cannot split an empty dataset")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    used_keys: set[Path] = set()
    val: list[ImageLabelPair] = []
    train: list[ImageLabelPair] = []

    def add_pair(target: list[ImageLabelPair], pair: ImageLabelPair, limit: int) -> bool:
        if pair.image in used_keys:
            return False
        if len(target) >= limit:
            return False
        target.append(pair)
        used_keys.add(pair.image)
        return True

    def add_group_minimum(target: list[ImageLabelPair], limit: int, minimum: int) -> None:
        for group in required_groups:
            while competition_group_counts(target).get(group, 0) < minimum:
                candidate = next(
                    (
                        pair
                        for pair in shuffled
                        if pair.image not in used_keys and group in groups_for_pair(pair)
                    ),
                    None,
                )
                if candidate is None:
                    break
                if not add_pair(target, candidate, limit):
                    break

    add_group_minimum(val, val_limit, min_val_instances_per_group)
    add_group_minimum(train, train_limit, min_train_instances_per_group)

    for pair in shuffled:
        if len(val) >= val_limit:
            break
        add_pair(val, pair, val_limit)

    if not val:
        raise ValueError("Validation split would be empty")

    for pair in shuffled:
        if len(train) >= train_limit:
            break
        add_pair(train, pair, train_limit)

    if not train:
        raise ValueError("Training split would be empty")
    return Split(train=sorted(train), val=sorted(val))


def class_counts(pairs: list[ImageLabelPair]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for pair in pairs:
        for line in pair.label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            counts[int(line.split()[0])] += 1
    return dict(sorted(counts.items()))


def groups_for_pair(pair: ImageLabelPair) -> set[str]:
    groups: set[str] = set()
    for line in pair.label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        group = class_group(int(line.split()[0]))
        if group != "unknown":
            groups.add(group)
    return groups


def competition_group_counts(pairs: list[ImageLabelPair]) -> dict[str, int]:
    counts: Counter[str] = Counter({group: 0 for group in COMPETITION_GROUPS})
    for pair in pairs:
        for line in pair.label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            group = class_group(int(line.split()[0]))
            if group != "unknown":
                counts[group] += 1
    return {group: counts[group] for group in COMPETITION_GROUPS}


def _write_image_list(path: Path, pairs: list[ImageLabelPair]) -> None:
    lines = [pair.image.resolve().as_posix() for pair in pairs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_split_outputs(split: Split, outputs_dir: Path, data_dir: Path) -> dict[str, Path]:
    splits_dir = ensure_dir(outputs_dir / "splits")
    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"
    _write_image_list(train_txt, split.train)
    _write_image_list(val_txt, split.val)

    source_yaml = yaml.safe_load((data_dir / "dataset.yaml").read_text(encoding="utf-8")) or {}
    dataset_yaml = outputs_dir / "dataset_demo.yaml"
    dataset_data = {
        "path": data_dir.resolve().as_posix(),
        "train": train_txt.resolve().as_posix(),
        "val": val_txt.resolve().as_posix(),
        "nc": int(source_yaml.get("nc", len(source_yaml.get("names", {})))),
        "names": source_yaml.get("names", {}),
    }
    dataset_yaml.write_text(
        yaml.safe_dump(dataset_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    summary_path = outputs_dir / "splits" / "summary.json"
    summary = {
        "train_images": len(split.train),
        "val_images": len(split.val),
        "train_class_counts": class_counts(split.train),
        "val_class_counts": class_counts(split.val),
        "train_group_counts": competition_group_counts(split.train),
        "val_group_counts": competition_group_counts(split.val),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"train": train_txt, "val": val_txt, "dataset": dataset_yaml, "summary": summary_path}


def create_configured_split(config: DemoConfig, pairs: list[ImageLabelPair]) -> Split:
    if config.split_strategy == "stratified_groups":
        return create_stratified_split(
            pairs,
            seed=config.seed,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            required_groups=config.required_val_groups,
            min_val_instances_per_group=config.min_val_instances_per_group,
            min_train_instances_per_group=config.min_train_instances_per_group,
        )
    if config.split_strategy == "random":
        return create_split(
            pairs,
            seed=config.seed,
            train_limit=config.train_limit,
            val_limit=config.val_limit,
            val_ratio=config.val_ratio,
        )
    raise ValueError(f"Unknown split_strategy: {config.split_strategy}")


def prepare(config: DemoConfig) -> dict[str, Path]:
    extract_zip_if_needed(config.zip_path, config.data_dir)
    pairs = discover_pairs(config.data_dir)
    split = create_configured_split(config, pairs)
    return write_split_outputs(split, config.outputs_dir, config.data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare demo train/validation splits.")
    parser.add_argument("--config", default="configs/demo.yaml", help="Path to demo YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    extract_zip_if_needed(config.zip_path, config.data_dir)
    pairs = discover_pairs(config.data_dir)
    counts = class_counts(pairs)
    split = create_configured_split(config, pairs)
    outputs = write_split_outputs(split, config.outputs_dir, config.data_dir)

    print(f"images={len(pairs)} labels={len(pairs)} boxes={sum(counts.values())}")
    print(f"class_counts={counts}")
    print(f"train={len(split.train)} val={len(split.val)}")
    for name, path in outputs.items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
