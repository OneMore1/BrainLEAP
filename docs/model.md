# BrainLEAP Model

The main experiments use a shared ViT-Base encoder conditioned on 128-dimensional RBF spatial-support codes. Its architecture is defined in `configs/brainleap.yaml`.

## Architecture

| Component | Setting |
| --- | --- |
| Transformer | 12 layers, 12 attention heads, width 768 |
| Input window | 200 time points |
| Temporal patch | 40 time points within one ROI |
| Prefix tokens | One CLS token and four register tokens |
| Position encoding | Learned temporal positions, shared across ROIs |
| Support encoding | 128-dimensional RBF code, LayerNorm and linear projection |
| Conditioning | Support projection added to regional signal tokens |
| Attention | Elementwise gating, Q/K RMSNorm |
| Encoder parameters | 96,240,896 |
| Pretraining projector | 768 -> 2048 -> 2048 -> 512, BatchNorm and ReLU |
| Encoder and projector parameters | 103,069,440 |

The stored positional tensor has shape `[1,5005,768]`, corresponding to the reference patch grid and prefix tokens. The encoder accepts different ROI counts; regional identity is supplied by support codes rather than an ROI-number embedding.

## Inputs and Representations

```text
signal          [batch, ROIs, 200]
geometry        [batch, ROIs, 128]
roi_valid_mask  [batch, ROIs]
```

The frozen encoder produces one 768-dimensional CLS vector per input window. With `--representation roi`, extraction saves one 768-dimensional vector per ROI after averaging contextualized tokens over temporal patches. The geometry code must correspond to the same ROI as its signal row.

## Configuration

- `configs/brainleap.yaml`: main-experiment encoder architecture for inference.
- `configs/pretrain.yaml`: architecture, augmentation and optimization settings for the training command.
- `configs/smoke.yaml`: a small model for the synthetic CPU example.

The loader checks the official checkpoint checksum from `configs/brainleap.yaml` before loading its tensors, then loads the encoder strictly and freezes it. For your own training run, use its model configuration; `--expected-sha256` can verify your own file. The main encoder uses RMSNorm for queries and keys and LayerNorm in the Transformer blocks.

Use the frozen RBF transform associated with the model when encoding another atlas. See [support encoding](geometry.md) and [downstream inference](downstream.md).
