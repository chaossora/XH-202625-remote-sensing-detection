# Stratified Split And Threshold Search Design

Date: 2026-06-25

## Context

The current demo can prepare data, train a small YOLO model, run inference, evaluate predictions, and render visualizations. The first smoke split used random sampling and produced a validation set with no vehicle targets. That makes the competition-style metrics incomplete because the scoring document evaluates ships, aircraft, and vehicles together and also compares per-target rankings later.

The current evaluator already computes TP, FP, FN, recall, and false discovery rate by the competition matching rules. The next improvement should make the validation split more representative and add a lightweight way to choose confidence thresholds without retraining.

## Goal

Improve the demo evaluation loop without doing long training:

1. Generate a deterministic validation split that includes all competition groups: ship, aircraft, and vehicle.
2. Record both fine-class and competition-group counts in the split summary.
3. Add confidence-threshold filtering to evaluation while keeping the current default evaluation command compatible.
4. Add a threshold search command that scans several confidence thresholds and writes JSON/CSV results.
5. Update the README with the new workflow.

This work does not try to improve model accuracy. It improves the credibility and usefulness of the local evaluation loop.

## Architecture

Extend the existing Python CLI toolkit:

- `configs/demo.yaml`: add split strategy settings and a threshold list.
- `src/prepare_data.py`: add group-aware split helpers and use them during `prepare`.
- `src/evaluate.py`: add a `min_confidence` argument that filters predictions before matching.
- `src/search_thresholds.py`: read the prepared validation split and prediction files, run evaluation repeatedly at configured thresholds, and write search artifacts.
- `README.md`: document the new commands and explain how to interpret threshold search.
- `tests/`: add focused tests for group-aware split selection, group counts, confidence filtering, and threshold-search output formatting.

The existing `train.py`, `infer.py`, and `visualize.py` commands should keep working without behavior changes.

## Split Design

The split logic should classify each image/label pair by the competition groups present in that image:

- `ship`: classes `0..3`
- `aircraft`: classes `4..23`
- `vehicle`: class `24`

The default split strategy should be `stratified_groups`. It should:

1. Shuffle deterministically using `seed`.
2. Select validation images until each required group appears at least `min_val_instances_per_group` times when possible.
3. Fill the rest of validation to `val_limit` using the same deterministic shuffled order.
4. Build the training set from the remaining images up to `train_limit`.

If a required group exists in the dataset but cannot reach the configured minimum before `val_limit`, the script should keep the best available count and print a warning. If a required group does not exist in the dataset, it should report that explicitly in the summary.

## Evaluation And Threshold Search

`evaluate_image` should accept an optional `min_confidence`. Predictions below that threshold should be ignored before descending-confidence matching.

The existing `python src/evaluate.py --config configs/demo.yaml` should still work. It should use the configured `conf` value unless the user passes `--min-confidence`.

Add `python src/search_thresholds.py --config configs/demo.yaml`. It should:

1. Read thresholds from `thresholds` in the config.
2. Evaluate the current validation split and prediction directory once per threshold.
3. Write `outputs/metrics/threshold_search.json`.
4. Write `outputs/metrics/threshold_search.csv`.
5. Print a concise table with threshold, TP, FP, FN, recall, and FDR.

The threshold search uses existing prediction files. Users should rerun `infer.py` at a very low confidence first so that threshold search has enough candidate predictions.

## Error Handling

Scripts should fail clearly when:

- `data/dataset.yaml` or image/label pairs are missing.
- The split would have an empty train or validation set.
- `outputs/splits/val.txt` is missing.
- Prediction files are missing or malformed.
- The threshold list is empty or contains values outside `[0.0, 1.0]`.

Warnings are acceptable when a required group is rare and cannot meet the requested validation minimum.

## Testing And Verification

Add tests that prove:

- Group detection from label files works for ship, aircraft, and vehicle.
- Stratified split includes vehicle targets when vehicle-labeled images are available.
- Split summaries include group counts.
- Evaluation filters out predictions below `min_confidence`.
- Threshold search writes one result row per configured threshold.

Final verification should include:

- `python -m pytest -q`
- `python src/prepare_data.py --config configs/demo.yaml`
- `python src/infer.py --config configs/demo.yaml`
- `python src/evaluate.py --config configs/demo.yaml`
- `python src/search_thresholds.py --config configs/demo.yaml`

The expected outcome is a validation summary that includes nonzero ship, aircraft, and vehicle counts, plus threshold search files under `outputs/metrics/`.

## Non-Goals

- Do not retrain a longer baseline in this change.
- Do not add large-image tiling or 10,000 x 10,000 scene stitching.
- Do not change the Ultralytics training command beyond what is needed for compatibility.
- Do not claim that the selected threshold meets the competition thresholds.

