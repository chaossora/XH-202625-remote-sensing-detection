# Group Threshold Search Design

Date: 2026-06-25

## Context

The baseline GPU run completed on the stratified baseline validation split.

Current global threshold search results show that a single confidence threshold is useful but blunt:

- At `threshold=0.25`: Overall TP=1061, FP=313, FN=68, Recall=0.9398, FDR=0.2278.
- At lower thresholds, Recall improves but false detections rise sharply.

The per-group metrics at the current baseline threshold show uneven behavior:

- `ship`: TP=147, FP=53, FN=29, Recall=0.8352, FDR=0.2650
- `aircraft`: TP=913, FP=250, FN=34, Recall=0.9641, FDR=0.2150
- `vehicle`: TP=1, FP=10, FN=5, Recall=0.1667, FDR=0.9091

The main problem is not overall model viability. The immediate tuning problem is that one global confidence threshold forces `ship`, `aircraft`, and `vehicle` to share the same precision/recall tradeoff even though their current behavior is very different.

## Goal

Add a fast post-processing tool that searches separate confidence thresholds for `ship`, `aircraft`, and `vehicle` using the already-generated YOLO prediction files.

This should produce a ranked CSV/JSON report that helps choose a better threshold combination before spending time on more training.

## Proposed Approach

Create `src/search_group_thresholds.py`.

The script should:

1. Load the configured validation split and existing `outputs/predictions/*.txt`.
2. Evaluate predictions with thresholds selected by prediction group:
   - `ship` predictions use the configured ship threshold.
   - `aircraft` predictions use the configured aircraft threshold.
   - `vehicle` predictions use the configured vehicle threshold.
3. Reuse the existing competition-style matching behavior:
   - Detection classes map to competition groups via `class_group`.
   - Aircraft subclasses can match other aircraft subclasses.
   - Vehicle uses the lower IoU threshold already implemented in `evaluate.py`.
4. Enumerate threshold combinations:
   - `ship`: `0.10, 0.15, 0.20, 0.25, 0.30`
   - `aircraft`: `0.15, 0.20, 0.25, 0.30, 0.35, 0.40`
   - `vehicle`: `0.001, 0.005, 0.01, 0.05, 0.10, 0.15`
5. Write:
   - `outputs/metrics/group_threshold_search.json`
   - `outputs/metrics/group_threshold_search.csv`
6. Print the best few rows to the console.

## Ranking Rule

Each output row should include:

- `ship_threshold`
- `aircraft_threshold`
- `vehicle_threshold`
- overall `tp`, `fp`, `fn`, `recall`, `fdr`
- per-group `tp`, `fp`, `fn`, `recall`, `fdr` for `ship`, `aircraft`, and `vehicle`

Rows should be sorted for practical model selection:

1. Prefer rows with overall `recall >= 0.90`.
2. Within those, sort by lowest overall `fdr`.
3. Tie-break with highest overall `recall`.
4. If no row reaches overall `recall >= 0.90`, sort all rows by highest recall, then lowest FDR.

This rule keeps the search aligned with the current baseline goal: reduce false detections without destroying recall.

## Architecture

The implementation should keep the current evaluation behavior as the source of truth.

`src/evaluate.py` should gain a small helper that can evaluate one image with per-group confidence thresholds, or the new script should filter predictions by group before calling `evaluate_image`. The preferred design is to add a reusable helper because future diagnostics can reuse it.

`src/search_group_thresholds.py` should own threshold grid enumeration, output formatting, and CLI behavior. It should not run training or inference.

Tests should cover the group-filtering behavior independently from the full dataset.

## CLI

Run:

```powershell
python src/search_group_thresholds.py --config configs/baseline.yaml
```

Optional CLI flags can override threshold grids:

```powershell
python src/search_group_thresholds.py --config configs/baseline.yaml --ship-thresholds 0.15 0.2 0.25 --aircraft-thresholds 0.25 0.3 --vehicle-thresholds 0.001 0.01 0.05
```

The default grid should work without extra arguments.

## Output Contract

JSON output should be a list of row objects in ranked order.

CSV output should contain one row per threshold combination. Column names should be explicit and stable, for example:

- `ship_threshold`, `aircraft_threshold`, `vehicle_threshold`
- `overall_tp`, `overall_fp`, `overall_fn`, `overall_recall`, `overall_fdr`
- `ship_tp`, `ship_fp`, `ship_fn`, `ship_recall`, `ship_fdr`
- `aircraft_tp`, `aircraft_fp`, `aircraft_fn`, `aircraft_recall`, `aircraft_fdr`
- `vehicle_tp`, `vehicle_fp`, `vehicle_fn`, `vehicle_recall`, `vehicle_fdr`

## Verification

Implementation verification should include:

- `python -m pytest -q`
- `python src/search_group_thresholds.py --config configs/baseline.yaml`
- Confirm `outputs/metrics/group_threshold_search.csv` exists and has one header row plus 180 data rows.
- Confirm `outputs/metrics/group_threshold_search.json` contains 180 ranked rows.
- Confirm at least one printed or stored row has `overall_recall >= 0.90`.

The expected combination count is `5 * 6 * 6 = 180`.

## Non-Goals

- Do not retrain the model.
- Do not rerun inference as part of this search.
- Do not change the competition matching logic.
- Do not implement image tiling or model architecture changes.
- Do not claim final competition performance from validation-only threshold tuning.
