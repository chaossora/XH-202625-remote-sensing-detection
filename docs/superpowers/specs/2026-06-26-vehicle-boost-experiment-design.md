# Vehicle Boost Experiment Design

## Goal

Improve vehicle recall on the current validation split while keeping the existing baseline workflow reproducible. The first experiment optimizes for vehicle recall, then reports the effect on overall Recall and FDR so we can decide whether the gain is worth keeping.

## Current Evidence

The latest vehicle diagnostics report shows:

- Vehicle TP / FP / FN: 1 / 23 / 5.
- Vehicle recall: 0.1667.
- Vehicle false discovery rate: 0.9583.
- False positives are concentrated in a small number of images, especially `MAR20_1893.jpg` and `MAR20_255.jpg`.
- False negatives are all from `fsc_TG-N24.21-E120.59-lv20-Google_crop0002.jpg`; two missed boxes are near an image edge.
- Raising the vehicle confidence threshold alone is not a good first fix because the only true positive has confidence 0.322852, while several false positives are above that confidence.

## Recommended Approach

Create a vehicle-focused training experiment that increases how often vehicle-positive images appear in training while preserving the baseline split and evaluation process.

The experiment will:

1. Keep `configs/baseline.yaml` unchanged.
2. Create a new config for the experiment, tentatively `configs/vehicle_boost.yaml`.
3. Add a reusable way to write an oversampled training list where images containing vehicle annotations appear multiple times.
4. Train with GPU when available, using `runs/detect/vehicle_boost` as the run name.
5. Reuse the same evaluation chain after training: inference, group threshold search, vehicle diagnostics export, and a baseline-vs-experiment comparison report.

## Experiment Configuration

The first pass will use a conservative model-side change:

- Model: `yolov8n.pt`.
- Image size: 768.
- Epochs: 30.
- Batch: 8 unless the GPU reports memory pressure; then lower batch size.
- Device: `0` when CUDA is available, otherwise `cpu`.
- Validation split: the same stratified validation set generated from the baseline config.
- Training list: baseline train images plus repeated vehicle-positive train images.
- Vehicle repeat factor: 4 by default.

This keeps the experiment small enough to run locally while directly addressing the observed vehicle underrepresentation.

## Components

### Vehicle Boost Split Writer

Add a script or extend the existing data preparation flow to write:

- `outputs/vehicle_boost/splits/train.txt`
- `outputs/vehicle_boost/splits/val.txt`
- `outputs/vehicle_boost/dataset.yaml`
- `outputs/vehicle_boost/splits/summary.json`

The validation list must match the baseline validation list exactly. The train list may contain repeated image paths. The summary must include total train lines, unique train images, vehicle-positive unique images, and repeat factor.

### Experiment Config

Add `configs/vehicle_boost.yaml` with separate output paths and run name so it does not overwrite baseline outputs. The config should make it obvious that this is an experiment, not the canonical baseline.

### Comparison Report

Add a comparison script or report command that reads baseline and vehicle boost metrics and writes:

- `outputs/vehicle_boost/comparison.json`
- `outputs/vehicle_boost/comparison.md`

The report must include vehicle TP/FP/FN, vehicle recall, vehicle FDR, overall TP/FP/FN, overall recall, and overall FDR for both runs.

## Success Criteria

The experiment is considered promising if:

- Vehicle recall improves over 0.1667 on the same validation split.
- Overall recall and FDR are reported alongside vehicle metrics.
- The experiment generates fresh vehicle diagnostics so the new FP/FN pattern can be inspected.

The experiment is not considered successful solely because training completes.

## Non-Goals

- Do not change the competition metric implementation.
- Do not change `configs/baseline.yaml`.
- Do not manually edit labels in this experiment.
- Do not introduce a new model family beyond YOLO for this pass.
- Do not optimize for leaderboard submission packaging in this pass.

## Risks

- Oversampling can increase vehicle false positives. The comparison report must make this visible.
- Repeating whole images may duplicate non-vehicle objects too. If the first pass improves recall but worsens FDR too much, the next experiment should create vehicle-centered crops rather than repeat full images.
- A larger image size may require lowering batch size on the RTX 4060 Laptop GPU.

## Verification

Implementation must verify:

- Unit tests for the vehicle boost split writer.
- The generated validation split exactly matches the baseline validation split.
- Training, inference, threshold search, diagnostics export, and comparison report run end to end.
- The final report states whether vehicle recall improved compared with baseline.
