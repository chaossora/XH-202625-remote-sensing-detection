# B90 MKSNet-Lite + GCD Adaptation + Same-Weight Multiscale

## Status

The RTX3090 competition-metric search completed on 2026-07-26. The result is to
retain B90: neither a direct GCD epoch nor a B90/GCD interpolated checkpoint
beat it under the six official accuracy ranking signals. No GCD checkpoint was
promoted to multiscale validation.

This is a conservative B90 adaptation experiment, not joint MKSNet + GCD
training from a common pretrained start. The full-network epoch-1 experiment is
defined in [mksnet-gcd-joint.md](mksnet-gcd-joint.md).

The combined line contains all selected components:

- YOLO26s HBB detector and XH25 25-class taxonomy;
- MKSNet-Lite blocks at layers 17 and 21;
- the verified B90 checkpoint as the only initialization;
- GCD bounding-box loss while retaining DFL;
- blended CIoU/GCD task assignment;
- frozen backbone and low-learning-rate no-warmup fine-tuning;
- interpolation back toward B90 to control regression;
- one selected checkpoint used at 1024, 1280, and 1536;
- deterministic class-group multiscale fusion.

## Result

The search first evaluated all 30 saved epochs from the loss-only,
assignment-weight 0.25, and assignment-weight 1.00 runs with the same 1024
inference and frozen B90 postprocessing policy. B90 remained the direct
six-metric winner.

Five complementary GCD epochs were then interpolated back toward B90 at
`alpha=0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00`, producing 35 candidates.
The selector included B90, applied the overall Recall/FDR hard gates, and
ranked aircraft, ship, and vehicle Recall high-to-low and FDR low-to-high.

| Candidate | Six-rank sum | W/L/T vs B90 | Aircraft R/FDR | Ship R/FDR | Vehicle R/FDR |
| --- | ---: | ---: | ---: | ---: | ---: |
| B90 | **38** | 0/0/6 | 0.991988 / 0.011252 | 0.813433 / 0.148438 | 0.794872 / 0.225000 |
| GCD-Loss epoch 4, alpha 0.85 | 72 | 2/2/2 | 0.990168 / 0.013425 | 0.813433 / 0.143979 | 0.794872 / 0.215190 |
| GCD-Loss epoch 4, alpha 0.70 | 74 | 3/2/1 | 0.989075 / 0.013440 | 0.813433 / 0.143979 | 0.807692 / 0.212500 |
| Full GCD epoch 5, alpha 1.00 | 116 | 2/4/0 | 0.991260 / 0.018038 | 0.820896 / 0.164557 | 0.833333 / 0.235294 |

Lower FDR is better. Full GCD (`assignment_weight=1.00`) improved ship and
vehicle Recall, but regressed aircraft Recall and all three FDR items. Its
Ultralytics AP signal therefore did not make it the competition winner.

The final selector artifact is
`outputs/xh25/mksnet-gcd-combined/competition-interpolation/selection.json`.
The promoted-path checkpoint was restored to B90 and verified against SHA256
`f0b8c2dcf439437035d1f7afc2211443d411593a02a7f4ce9f5d6e5ad1423b17`.
The rank sum is a model-selection proxy over this fixed candidate set; the
official leaderboard rank also depends on other teams' submitted results.

## Required Base

Place the verified checkpoint at:

```text
outputs/xh25/all-metrics-search/b90-multiscale/final/best-all-metrics.pt
```

Required SHA256:

```text
f0b8c2dcf439437035d1f7afc2211443d411593a02a7f4ce9f5d6e5ad1423b17
```

`train-mksnet-gcd` refuses a different hash, a plain 24-layer YOLO26 model, a
checkpoint without MKSNet-Lite at layers 17 and 21, or a non-XH25 class count.

## Phase 1: Frozen Fine-Tuning Matrix

All variants start from the same B90 checkpoint. Layers 0 through 16 stay
frozen, which leaves both MKSNet-Lite blocks and the detector head trainable.
The recipe fixes AdamW, LR `1e-5`, no warmup, no AMP, and saves every epoch.

GCD loss is enabled in every variant. Assignment weight defines:

| Weight | Regression | Assignment overlap | Purpose |
| ---: | --- | --- | --- |
| 0.00 | GCD + DFL | CIoU | loss-only control |
| 0.25 | GCD + DFL | 0.75 CIoU + 0.25 GCD | low-risk combined candidate |
| 1.00 | GCD + DFL | GCD | full paper endpoint |

Run on the RTX3090:

```bash
for spec in loss:0.00 blend025:0.25 both:1.00; do
  name="${spec%%:*}"
  weight="${spec##*:}"
  .venv/bin/xh-detect train-mksnet-gcd \
    --dataset-yaml datasets/xh25/dataset.yaml \
    --base-checkpoint outputs/xh25/all-metrics-search/b90-multiscale/final/best-all-metrics.pt \
    --epochs 10 \
    --image-size 1024 \
    --device 0 \
    --batch 8 \
    --workers 4 \
    --assignment-weight "$weight" \
    --learning-rate 0.00001 \
    --freeze 17 \
    --project runs/train \
    --name "xh25-b90-mksnet-gcd-${name}"
done
```

Do not continue a failed run or compare variants from different data manifests.

## Phase 2: Weight Interpolation

Direct GCD training previously increased Recall together with ship background
false positives. Do not treat Ultralytics `best.pt` as the competition endpoint.
First evaluate every saved epoch with the same 1024 inference and postprocessing
policy. Select the competition endpoint for each GCD variant from aircraft,
ship, and vehicle Recall/FDR, then interpolate those endpoints back toward B90.

Example:

```bash
for alpha in 0.10 0.25 0.40 0.55 0.70 0.85 1.00; do
  label="${alpha/./}"
  .venv/bin/xh-detect interpolate-checkpoints \
    --base-checkpoint outputs/xh25/all-metrics-search/b90-multiscale/final/best-all-metrics.pt \
    --tuned-checkpoint runs/train/xh25-b90-mksnet-gcd-blend025/weights/best.pt \
    --output-checkpoint "outputs/xh25/mksnet-gcd-combined/candidates/blend025-a${label}.pt" \
    --alpha "$alpha"
done
```

Repeat for saved epochs around the best epoch when the direct best checkpoint
does not pass every frozen gate.

After the reports are available, select candidates with the competition
accuracy contract:

```bash
.venv/bin/xh-detect select-six-metric-checkpoint \
  --reports-dir outputs/xh25/mksnet-gcd-combined/interpolation/reports \
  --baseline-report outputs/xh25/mksnet-gcd-combined/b90-1024-report.json \
  --output-path outputs/xh25/mksnet-gcd-combined/interpolation/selection.json
```

The selector applies the overall Recall/FDR hard gates, ranks the three Recall
items high-to-low and the three FDR items low-to-high, rejects Pareto-dominated
candidates, and uses wins/losses against B90 as deterministic tie breakers.
B90 remains in the candidate set and wins when no interpolated model is better.

## Phase 3: Single-Checkpoint Promotion

Before multiscale inference, every candidate must be evaluated at 1024 against
both comparison contracts:

1. Ultralytics Precision, Recall, mAP50, and mAP50-95;
2. aircraft, ship, and vehicle Recall/FDR with competition IoU thresholds.

The frozen B90 values are:

| Metric | B90 gate |
| --- | ---: |
| Precision | 0.943814 |
| Recall | 0.934280 |
| mAP50 | 0.954427 |
| mAP50-95 | 0.773016 |
| Aircraft Recall / FDR | 0.995994 / 0.011565 |
| Ship Recall / FDR | 0.845771 / 0.147870 |
| Vehicle Recall / FDR | 0.782051 / 0.175676 |

AP values are single-checkpoint standard validation results. The six coarse
values above are the final B90 multiscale values and therefore form the final,
not the pre-multiscale, promotion contract. Keep the single-scale B90 reports
beside candidate reports to avoid mixing those stages.

Copy only the selected interpolated checkpoint to:

```text
outputs/xh25/mksnet-gcd-combined/final/best.pt
```

Record its SHA256 before inference.

## Phase 4: Same-Weight Multiscale

Generate raw low-threshold predictions from the selected single checkpoint:

```bash
for size in 1024 1280 1536; do
  .venv/bin/xh-detect infer-dataset \
    --images-dir datasets/xh25/images/val \
    --image-map-json datasets/xh25/manifests/val-image-map.json \
    --config-path "configs/xh25-mksnet-gcd-combined-${size}.yaml" \
    --output-json "outputs/xh25/mksnet-gcd-combined/raw-${size}.json"
done
```

Start diagnosis with the old B90 policy:

```bash
.venv/bin/xh-detect fuse-same-weight-multiscale \
  --predictions-1024 outputs/xh25/mksnet-gcd-combined/raw-1024.json \
  --predictions-1280 outputs/xh25/mksnet-gcd-combined/raw-1280.json \
  --predictions-1536 outputs/xh25/mksnet-gcd-combined/raw-1536.json \
  --image-map-json datasets/xh25/manifests/val-image-map.json \
  --policy-yaml configs/xh25-mksnet-gcd-combined-fusion-seed.yaml \
  --output-json outputs/xh25/mksnet-gcd-combined/predictions-seed-policy.json
```

The seed policy is not a final configuration. GCD changes confidence ordering,
so class thresholds and supplement rules must be recalibrated and checked with
source-grouped folds before promotion.

## Stop Conditions

- Reject a candidate that improves AP but cannot control ship FDR.
- Reject a calibration with any infeasible fold or unstable threshold range.
- Do not run 1280/1536 until a single-checkpoint candidate has a credible 1024
  result.
- Do not call the result final before RTX3090 end-to-end latency is measured.
- Keep B90 unchanged as the rollback checkpoint throughout the experiment.
