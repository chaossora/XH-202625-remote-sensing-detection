# Vehicle Diagnostics Export Design

Date: 2026-06-25

## Context

The baseline model is now trained and evaluated with group-specific threshold search. The best ranked group-threshold row currently is:

- `ship_threshold`: 0.30
- `aircraft_threshold`: 0.35
- `vehicle_threshold`: 0.15
- Overall TP=1022, FP=217, FN=107, Recall=0.9052, FDR=0.1751

The overall result improved versus the global threshold, but vehicle remains weak:

- Vehicle TP=1, FP=23, FN=5, Recall=0.1667, FDR=0.9583

Before spending GPU time on more training, we need to inspect vehicle mistakes directly. The key question is whether vehicle misses are caused by tiny targets, bad labels, class confusion, or background false positives.

## Goal

Add a diagnostic export tool that identifies vehicle true positives, false positives, and false negatives on the validation split, then writes both image overlays and a structured manifest.

The tool should make it quick to inspect vehicle failure modes and decide the next model improvement step.

## Proposed Approach

Create `src/export_vehicle_diagnostics.py`.

The script should:

1. Load the configured validation split.
2. Load existing prediction files from `outputs/predictions/`.
3. Load thresholds from the top row of `outputs/metrics/group_threshold_search.json` by default.
4. Allow CLI overrides for `--ship-threshold`, `--aircraft-threshold`, and `--vehicle-threshold`.
5. Match predictions to ground truth using the same competition-style logic:
   - Group matching via `class_group`.
   - Vehicle IoU threshold 0.35.
   - Non-vehicle IoU threshold 0.50.
   - Confidence filtering by prediction group threshold.
6. Export vehicle-only diagnostic cases:
   - vehicle true positive matched pairs
   - vehicle false positive predictions
   - vehicle false negative ground-truth boxes
7. Write annotated images and manifest files under `outputs/diagnostics/vehicle/`.

## Matching Design

Add reusable matching helpers to `src/evaluate.py` or implement a focused helper in the new diagnostics script. The preferred design is a reusable helper so future diagnostics can inspect other groups.

The helper should return per-image match details, not only aggregate counts:

- matched pairs: prediction index, ground-truth index, group, IoU
- false-positive prediction indexes
- false-negative ground-truth indexes

The helper must preserve existing evaluation behavior:

- predictions are sorted by confidence descending before matching
- each ground-truth box can be matched at most once
- prediction and ground-truth groups must match
- IoU threshold comes from `iou_threshold(gt.cls)`

## Output Files

Write these directories:

- `outputs/diagnostics/vehicle/true_positives/`
- `outputs/diagnostics/vehicle/false_positives/`
- `outputs/diagnostics/vehicle/false_negatives/`

Write these manifests:

- `outputs/diagnostics/vehicle/manifest.json`
- `outputs/diagnostics/vehicle/manifest.csv`

Each manifest row should include:

- `case_type`: `true_positive`, `false_positive`, or `false_negative`
- `image`
- `output_image`
- `gt_class`
- `pred_class`
- `confidence`
- `iou`
- `x_center`
- `y_center`
- `width`
- `height`

For false negatives, prediction fields should be empty or `null`.
For false positives, ground-truth fields should be empty or `null`.

## Annotation Design

Each exported image should copy the source image and draw only the relevant vehicle diagnostic marks:

- true-positive vehicle GT box: yellow
- true-positive vehicle prediction box: orange
- false-positive vehicle prediction box: red
- false-negative vehicle GT box: blue

Image filenames should be stable and traceable, for example:

- `image_stem_tp_000.jpg`
- `image_stem_fp_000.jpg`
- `image_stem_fn_000.jpg`

## CLI

Default command:

```powershell
python src/export_vehicle_diagnostics.py --config configs/baseline.yaml
```

Optional threshold override:

```powershell
python src/export_vehicle_diagnostics.py --config configs/baseline.yaml --ship-threshold 0.30 --aircraft-threshold 0.35 --vehicle-threshold 0.15
```

Optional output override:

```powershell
python src/export_vehicle_diagnostics.py --config configs/baseline.yaml --output-dir outputs/diagnostics/vehicle
```

The command should print counts for vehicle TP, FP, and FN.

## Verification

Implementation verification should include:

- `python -m pytest -q`
- A focused synthetic test proving the matching helper distinguishes vehicle TP, FP, and FN.
- A focused synthetic test proving the diagnostics exporter writes manifest rows and images.
- `python src/export_vehicle_diagnostics.py --config configs/baseline.yaml`
- Confirm `outputs/diagnostics/vehicle/manifest.csv` and `.json` exist.
- Confirm the manifest contains vehicle case rows and printed counts match the manifest counts.

## Non-Goals

- Do not retrain the model.
- Do not rerun inference.
- Do not alter aggregate evaluation metrics.
- Do not change threshold search ranking.
- Do not build an interactive UI.
- Do not claim final competition performance from this diagnostic export.
