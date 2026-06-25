# Train Stratification And Baseline Config Design

Date: 2026-06-25

## Context

The demo now uses a stratified validation split and supports confidence threshold search. The current validation split includes all competition groups:

- `ship`: 59 instances
- `aircraft`: 305 instances
- `vehicle`: 6 instances

However, the current training subset has no vehicle instances:

- `ship`: 201 instances
- `aircraft`: 1274 instances
- `vehicle`: 0 instances

That means the smoke model cannot learn the vehicle group at all. Before running longer training, the split logic should guarantee that the training subset also contains all required competition groups.

## Goal

Improve the data preparation and baseline workflow so that:

1. The training subset contains `ship`, `aircraft`, and `vehicle` targets when they exist in the dataset.
2. The validation subset continues to contain `ship`, `aircraft`, and `vehicle` targets.
3. The demo smoke configuration remains quick.
4. A separate baseline configuration can be used for a more meaningful run without editing `configs/demo.yaml`.

## Architecture

Extend the existing CLI toolkit:

- `src/prepare_data.py`: update stratified split logic so both train and val meet group minimums when possible.
- `configs/demo.yaml`: keep the current small smoke settings.
- `configs/baseline.yaml`: add a larger baseline profile with higher train/val limits and more epochs.
- `README.md`: document when to use demo versus baseline config.
- Tests: add coverage proving train and val both receive required groups.

The existing train, infer, evaluate, visualize, and threshold search commands should work with either config path.

## Split Design

The split should still use deterministic shuffling with `seed`.

For `split_strategy: stratified_groups`, the split builder should:

1. Select validation images until each required group reaches `min_val_instances_per_group` when possible.
2. Select training images from the remaining pool until each required group reaches `min_train_instances_per_group` when possible.
3. Fill validation up to `val_limit`.
4. Fill training up to `train_limit`.
5. Ensure no image appears in both train and val.

If a group exists in the full dataset but cannot meet the configured minimum, the summary should still show the best available count. The script should not fail unless train or val would be empty.

## Config Design

Add:

- `min_train_instances_per_group` to both demo and baseline configs.
- `configs/baseline.yaml` as a copy-like profile with larger limits.

Suggested baseline defaults:

- `train_limit: 1200`
- `val_limit: 240`
- `epochs: 20`
- `batch: 8`
- `imgsz: 640`
- `conf: 0.001`

These defaults are still modest and can run on CPU if needed, but are meant to be more useful on GPU.

## Verification

Final verification should include:

- `python -m pytest -q`
- `python src/prepare_data.py --config configs/demo.yaml`
- Check `outputs/splits/summary.json` has nonzero train and val group counts for ship, aircraft, and vehicle.
- `python src/prepare_data.py --config configs/baseline.yaml`
- Check the baseline split summary also has nonzero train and val group counts for all required groups.

Long baseline training is not required in this change. Running a full `epochs: 20` baseline is a follow-up execution step once the split is correct.

## Non-Goals

- Do not implement large-image tiling.
- Do not change the model architecture.
- Do not run long training as part of this code change.
- Do not claim competition-threshold performance.

