# Frozen Features and Readouts

## Extract Features

```bash
brainleap-extract --config configs/brainleap.yaml --manifest data/downstream.csv --checkpoint checkpoints/brainleap.pth --output outputs/features --device cuda --batch-size 8
```

The checkpoint is loaded with strict encoder-key and shape checks. Full SSL state dictionaries are accepted; projector/loss state is excluded from encoder inference. PyTorch `weights_only=True` is the default. Use `--trust-checkpoint` only for a checkpoint you control that genuinely requires Python-object unpickling.

The output contains:

- `features.npy`: one CLS vector per manifest row, 768 dimensions for the main model.
- `metadata.csv`: original row order, partition, atlas and labels.
- `receipt.json`: checkpoint hash, paired transform identity (if configured), representation, tensor count and normalization.

For contextualized regional features, use `--representation roi`. Each record is saved separately as `roi_000000.npy`, with shape `R x 768`, averaging its patch tokens over time. These are not CLS features; fit the intended regional head explicitly. The bundled linear-probe command accepts CLS feature caches only.

## Fit a Readout

```bash
brainleap-probe --features outputs/features --atlas atlas_a --task regression --label-col age --output outputs/age_atlas_a
brainleap-probe --features outputs/features --atlas atlas_a --task classification --label-col diagnosis --output outputs/diagnosis_atlas_a
```

Each fit uses a single atlas. StandardScaler and head parameters are fitted only on training rows. Ridge alpha is selected by validation MAE from `[0.01,0.1,1,10,100,1000]`; balanced logistic-regression C is selected by validation weighted F1 from `[0.001,0.01,0.1,1,10,100]`. Validation rows are not refitted into the final head. Outputs are a portable `readout.npz`, test predictions and metrics. This public example specifies its own explicit regularization grid; use the paper's cohort-specific protocol when reproducing a reported benchmark.

Regression reports MAE, RMSE and Pearson correlation when defined. Classification reports weighted F1, balanced accuracy and binary AUC when both classes occur in the evaluation partition. Metrics are per manifest row/window unless you explicitly aggregate participants.

## Cross-Atlas Inference

Encode the target atlas using the same frozen RBF transform, extract features with the same checkpoint, then:

```bash
brainleap-predict --features outputs/target_features --readout outputs/age_atlas_a/readout.npz --label-col age --output outputs/age_transfer --split test
```

The source feature scaler, coefficients and intercept remain unchanged. No target labels are used to fit or calibrate the model. The default is `--split test`; `--split all` applies the head to every row for general inference and must not be described as test-set performance if it includes training/validation rows.

For a paired transfer comparison, use the same held-out participants/windows in source and target atlases and compare their predictions by identifier. The CLI does not automatically calculate paired transfer significance or pool multiple atlas scores.

## Python Interface

```python
from brainleap.checkpoint import load_encoder
from brainleap.data import temporal_zscore
from brainleap.utils import load_config
from brainleap.probe import apply_readout

encoder, receipt = load_encoder("checkpoints/brainleap.pth", load_config("configs/brainleap.yaml"), device="cuda")
# sample: signal [B,R,200], geometry [B,R,128], roi_valid_mask [B,R]
sample = {**sample, "signal": temporal_zscore(sample["signal"])}  # When starting from raw signals
features = encoder(sample)
prediction, probabilities = apply_readout("outputs/age/readout.npz", features.detach().cpu().numpy())
```

The manifest loader already returns z-scored signals; do not normalize those a second time.
