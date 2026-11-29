# Pretraining

## Data and Views

Provide one manifest row per recording/window and atlas, with participant-disjoint training and validation partitions. The loader concatenates the atlas-specific `(signal, geometry)` rows of the same window, then samples 800 pairs. Every ROI subset operation applies the same indices to signal and geometry.

Two global views sample 40-70% of the pool (at least 200 rows), crop 60-100% of time and resize to 200 frames. Six local views sample 20-40% of a global source (at least 50 rows), crop 30-60% of time and resize to 80 frames. Half the local views inherit each global source. Geometry rows are selected, not interpolated across ROIs.

Each full ROI window is first scaled to [-1, 1], so zero-filled time masks use the midpoint of the window's range. Perturbations include ROI-wise amplitude scaling, ROI-wise jitter, ROI masking, a short shared time mask and shifts of at most two samples. The first global view is weaker than the second; local views are stronger. Views are finally z-scored per ROI. Validation uses fixed per-record random seeds, no perturbations, and the same crop normalization.

## Objective

The same encoder and projector process all views. Projector BatchNorm is applied to the concatenated view features once. Let `z_(v,b)` denote a projection and `centre_b` the mean of its two global projections:

```text
alignment = mean_(v,b,d) (z_(v,b,d) - centre_(b,d))^2
loss = 0.95 * alignment + 0.05 * SIGReg(all global/local projections)
```

The centre is not detached. SIGReg uses normalized random directions, 17 integration points from 0 to 3 and the Gaussian characteristic-function target. See [the method reference](https://arxiv.org/abs/2511.08544).

## Main training run

```bash
torchrun --standalone --nproc_per_node=4 -m brainleap.training --config configs/pretrain.yaml --manifest data/main_pretrain.csv --output outputs/pretrain --device cuda
```

The main recipe uses 47,943 training windows, four GPU ranks, 16 records per rank, FP16, FSDP and activation checkpointing. It runs **160 epochs** and exports the final checkpoint (`epoch_0159.pth`). The learning-rate and weight-decay schedules have a **400-epoch horizon**: training stops at epoch 160 without compressing the cosine curves.

AdamW uses betas 0.9 and 0.999, peak LR 0.0025 at batch 64, linear warm-up over 1,000 steps, cosine LR toward 1e-6 and cosine weight decay from 0.0005 toward 0.05. The gradient norm is clipped at 3.0. Layerwise LR decay is 0.9; the RBF projection, register tokens and projector use the full scheduled LR.

Validation alignment loss and cross-record CLS dispersion are diagnostics, not checkpoint selection criteria. Only a finished run writes `selected_checkpoint.json`. To pause after an epoch, pass `--stop-after-epoch` with its zero-based index. To resume, repeat the same launch command and add `--resume outputs/pretrain/last.pth`. Resume restores model, optimizer, gradient scaler and step counters, not the previous data-loader RNG stream. Use a fresh output directory for a new run.

For a short synthetic run use `configs/smoke.yaml`; `--max-steps` sets a shorter update budget. Its selected checkpoint is the endpoint of that short run, not the 160-epoch model.
