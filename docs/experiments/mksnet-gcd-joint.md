# MKSNet-Lite + GCD Joint Training

## Purpose

This experiment answers whether MKSNet-Lite and GCD work when optimized
together from epoch 1. It is distinct from the B90 adaptation experiment,
which froze early layers and applied GCD for only 10 low-learning-rate epochs.

All runs use one immutable MKSNet-Lite initialization derived from the same
`yolo26s.pt` checkpoint:

- every shape-compatible YOLO26s layer is mapped to the 26-layer MKSNet model;
- the 80-class pretrained Detect head is skipped because XH25 has 25 classes;
- the two inserted MKSNet-Lite blocks start as identity residuals;
- the resulting checkpoint SHA256 is required by every training command;
- all model layers remain trainable for all 80 epochs.

## Matched Matrix

| Variant | Regression | Assignment overlap |
| --- | --- | --- |
| `baseline` | CIoU + DFL | CIoU |
| `loss` | GCD + DFL | CIoU |
| `blend025` | GCD + DFL | 0.75 CIoU + 0.25 GCD |
| `full` | GCD + DFL | GCD |

The dataset, initialization, seed, optimizer, image size, batch size, warmup,
augmentation defaults, and epoch count are identical across the four runs.

## Common Initialization

```bash
.venv/bin/xh-detect init-mksnet-lite-from-main \
  --main-checkpoint yolo26s.pt \
  --model-yaml configs/models/xh25-yolo26s-mksnet-lite.yaml \
  --output-checkpoint outputs/xh25/mksnet-gcd-joint/initial.pt \
  --allow-detect-head-mismatch

sha256sum outputs/xh25/mksnet-gcd-joint/initial.pt
```

The initialization report must show 23 transferred layers, skipped layer 25,
and identity blocks 17 and 21.

## RTX3090 Training

Replace `INITIAL_SHA256` with the digest produced above:

```bash
for variant in baseline loss blend025 full; do
  .venv/bin/xh-detect train-mksnet-gcd-joint \
    --dataset-yaml datasets/xh25/dataset.yaml \
    --initial-checkpoint outputs/xh25/mksnet-gcd-joint/initial.pt \
    --expected-sha256 INITIAL_SHA256 \
    --variant "$variant" \
    --epochs 80 \
    --image-size 1024 \
    --device 0 \
    --batch 8 \
    --workers 4 \
    --project runs/train \
    --name "xh25-mksnet-gcd-joint-${variant}-s42" \
    --seed 42
done
```

The command fixes AMP off, Ultralytics automatic optimizer selection, initial
learning rate 0.01, three warmup epochs, and `save_period=1`. It does not pass
`freeze`, so the complete MKSNet detector is optimized from the first epoch.

## Selection

Do not promote Ultralytics `best.pt` directly. Evaluate all 80 saved epochs
under one fixed 1024 competition policy, apply the overall Recall/FDR gates,
and rank aircraft, ship, and vehicle Recall/FDR with
`select-six-metric-checkpoint`.

Only a six-metric winner should proceed to:

1. interpolation with the common MKSNet initialization or another compatible
   joint checkpoint;
2. grouped threshold calibration;
3. same-checkpoint 1024/1280/1536 inference;
4. RTX3090 10000 x 10000 latency validation.

