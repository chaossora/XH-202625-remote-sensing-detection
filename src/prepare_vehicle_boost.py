from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.prepare_data import (
    ImageLabelPair,
    Split,
    class_counts,
    competition_group_counts,
    create_configured_split,
    discover_pairs,
    extract_zip_if_needed,
    groups_for_pair,
)


def vehicle_positive_pairs(pairs: list[ImageLabelPair]) -> list[ImageLabelPair]:
    return [pair for pair in pairs if "vehicle" in groups_for_pair(pair)]


def build_boosted_train_pairs(
    train_pairs: list[ImageLabelPair],
    repeat_factor: int,
) -> list[ImageLabelPair]:
    if repeat_factor < 1:
        raise ValueError("repeat_factor must be >= 1")
    boosted = list(train_pairs)
    vehicle_pairs = vehicle_positive_pairs(train_pairs)
    for _ in range(repeat_factor - 1):
        boosted.extend(vehicle_pairs)
    return boosted


def _write_image_list(path: Path, pairs: list[ImageLabelPair]) -> None:
    lines = [pair.image.resolve().as_posix() for pair in pairs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vehicle_boost_outputs(
    split: Split,
    outputs_dir: Path,
    data_dir: Path,
    repeat_factor: int,
) -> dict[str, Path]:
    splits_dir = ensure_dir(outputs_dir / "splits")
    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"
    boosted_train = build_boosted_train_pairs(split.train, repeat_factor=repeat_factor)
    _write_image_list(train_txt, boosted_train)
    _write_image_list(val_txt, split.val)

    source_yaml = yaml.safe_load((data_dir / "dataset.yaml").read_text(encoding="utf-8")) or {}
    dataset_yaml = outputs_dir / "dataset.yaml"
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

    vehicle_pairs = vehicle_positive_pairs(split.train)
    summary_path = splits_dir / "summary.json"
    summary = {
        "repeat_factor": repeat_factor,
        "train_lines": len(boosted_train),
        "unique_train_images": len({pair.image for pair in split.train}),
        "vehicle_positive_unique_train_images": len({pair.image for pair in vehicle_pairs}),
        "val_images": len(split.val),
        "train_class_counts": class_counts(boosted_train),
        "val_class_counts": class_counts(split.val),
        "train_group_counts": competition_group_counts(boosted_train),
        "val_group_counts": competition_group_counts(split.val),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"train": train_txt, "val": val_txt, "dataset": dataset_yaml, "summary": summary_path}


def prepare_vehicle_boost(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    repeat_factor: int = 4,
) -> dict[str, Path]:
    config = load_config(config_path)
    target_outputs = Path(output_dir) if output_dir is not None else config.outputs_dir
    extract_zip_if_needed(config.zip_path, config.data_dir)
    pairs = discover_pairs(config.data_dir)
    split = create_configured_split(config, pairs)
    return write_vehicle_boost_outputs(
        split=split,
        outputs_dir=target_outputs,
        data_dir=config.data_dir,
        repeat_factor=repeat_factor,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare vehicle-boosted training split.")
    parser.add_argument("--config", default="configs/vehicle_boost.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--repeat-factor", type=int, default=4)
    args = parser.parse_args()

    outputs = prepare_vehicle_boost(
        args.config,
        output_dir=args.output_dir,
        repeat_factor=args.repeat_factor,
    )
    for name, path in outputs.items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
