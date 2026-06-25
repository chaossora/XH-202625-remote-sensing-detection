# Remote Sensing Detection Competition Demo Design

Date: 2026-06-25

## Context

The workspace contains:

- `比赛评分方案-V1.5.pdf`: scoring rules for an optical remote sensing land-target detection competition.
- `数据集.zip`: a YOLO-format dataset under `data/`, with `dataset.yaml`, `images/train`, and `labels/train`.

The competition evaluates detection of ships, aircraft, and vehicles. The hard initial thresholds are:

- Overall recall >= 85%.
- False discovery rate <= 20%.
- Inference time <= 20 seconds per 10,000 x 10,000 image on RTX3090-class hardware.

The dataset has 25 fine-grained classes and is imbalanced. The provided validation directory is effectively empty, so the demo must create its own reproducible validation split from the training files.

## Goal

Build a small but real end-to-end demo for the competition workflow:

1. Prepare the dataset from the zip file.
2. Create a deterministic train/validation split.
3. Train a lightweight YOLO model on a small subset by default.
4. Run inference on the validation split.
5. Evaluate predictions using the competition-style TP/FP/FN matching rules.
6. Save metrics, predictions, and visual inspection images.

The first version prioritizes a working, inspectable pipeline over leaderboard-quality accuracy.

## Architecture

Use a simple Python project layout:

- `README.md`: quickstart and expected outputs.
- `requirements.txt`: minimal Python dependencies.
- `configs/demo.yaml`: paths, split size, model name, image size, epochs, confidence threshold, and class grouping.
- `src/prepare_data.py`: extract or reuse the zip contents, validate the YOLO layout, and create demo split files.
- `src/train.py`: train a small YOLO model using Ultralytics.
- `src/infer.py`: run inference and export normalized prediction text files.
- `src/evaluate.py`: compute TP, FP, FN, recall, false discovery rate, and per-group metrics.
- `src/visualize.py`: render validation images with ground-truth and prediction boxes.
- `outputs/`: generated split files, trained run references, predictions, metrics, and visualizations.

The default command path should run on a small subset so the user can verify the workflow quickly.

## Data Flow

1. `prepare_data.py` extracts `数据集.zip` into `data/` if needed.
2. It reads `data/dataset.yaml`, discovers image/label pairs, and writes deterministic split lists under `outputs/splits/`.
3. `train.py` writes a derived YOLO dataset YAML that points at those split lists and launches a lightweight model such as `yolov8n.pt`.
4. `infer.py` loads the trained weights if present, otherwise a configured fallback model, then writes YOLO-style predictions with confidence scores.
5. `evaluate.py` matches predictions to ground truth by confidence order. Vehicle-like classes use IoU 0.35, and all other classes use IoU 0.50. It outputs JSON and CSV summaries.
6. `visualize.py` draws a small sample of validation images for manual inspection.

## Evaluation Semantics

The evaluator follows the scoring document:

- Predictions are processed from highest to lowest confidence.
- Each prediction can match at most one ground-truth box.
- Each ground-truth box can be matched at most once.
- A matched prediction is TP.
- An unmatched prediction, including a duplicate prediction on an already matched object, is FP.
- An unmatched ground-truth object is FN.
- Recall is `TP / (TP + FN)`.
- False discovery rate is `FP / (FP + TP)`.

For class grouping in this demo:

- Classes `0..3` are treated as ship classes.
- Classes `4..23` are treated as aircraft classes.
- Class `24` is treated as the vehicle class.

This grouping is inferred from `dataset.yaml` names and should be revisited if the organizer releases an official mapping.

## Error Handling

Scripts should fail with clear messages when:

- `数据集.zip` is missing.
- The zip does not contain `data/dataset.yaml`.
- Image and label stems do not match.
- The validation split would be empty.
- No trained weights are available and the fallback model cannot be loaded.

Generated outputs should be written under `outputs/` so reruns do not overwrite source data.

## Testing And Verification

Verification should include:

- A dataset inspection command that reports image count, label count, class counts, and split sizes.
- A smoke training command on a tiny subset.
- A smoke inference command that produces prediction text files.
- An evaluation command that produces metrics JSON/CSV.
- A visualization command that produces sample annotated images.

The initial demo is considered complete when the full command sequence runs successfully and writes all expected artifacts.

## Non-Goals

- Do not attempt full-scale competition training in the first pass.
- Do not claim the model meets the 85% recall or 20% FDR thresholds.
- Do not implement large-image tiling for 10,000 x 10,000 scenes yet.
- Do not add a web UI unless requested later.

