<div align="center">
  <h1>BrainLEAP</h1>
  <h3>Brain Atlases Are Spatial Tokenizers for fMRI Foundation Models</h3>
  <p>
    <a href="https://github.com/OneMore1/BrainLEAP"><img alt="GitHub Repository" src="https://img.shields.io/badge/GitHub-Repository-181717?style=flat-square&amp;logo=github&amp;logoColor=white"></a>
    <a href="https://huggingface.co/OneMore1/BrainLEAP"><img alt="Hugging Face Models" src="https://img.shields.io/badge/Hugging%20Face-Models-007ACC?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
  </p>
  <p>
    <a href="#overview">Overview</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="#support-encoding">Support Encoding</a> &middot;
    <a href="#pretraining">Pretraining</a> &middot;
    <a href="#downstream-prediction">Downstream</a> &middot;
    <a href="README_zh.md">中文</a>
  </p>
</div>

## Overview

An atlas determines how voxel-level fMRI activity is aggregated into regional time series. BrainLEAP treats this spatial definition as part of the model input: each regional signal is paired with a description of the support over which it was measured. Cross-atlas pretraining learns shared representations from different regional views of the same recording.

![BrainLEAP: atlas views, spatial support encoding and a shared fMRI model](assets/overview.png)

The repository provides:

- **RBF support encoding** from atlas masks, without using fMRI signals.
- **Cross-atlas pretraining** with a shared Transformer encoder and projector.
- **Frozen feature extraction** for whole-window and regional representations.
- **Downstream prediction and transfer** with training-only readouts and unchanged source-atlas heads.

[Model architecture](docs/model.md) | [Data format](docs/data.md) | [RBF formulation](docs/geometry.md) | [Training guide](docs/training.md) | [Downstream guide](docs/downstream.md)

Model weights and the paired RBF/PCA transform: [Hugging Face](https://huggingface.co/OneMore1/BrainLEAP/tree/8e95123cc153329ff7fc79e2e73799653071e1fa).

## Quick Start

### 1. Install

Download or clone this source repository before running:

```bash
cd BrainLEAP
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Install PyTorch and torchvision for your hardware using the [PyTorch instructions](https://pytorch.org/get-started/locally/), then install BrainLEAP:

```bash
python -m pip install -e ".[dev]"
```

Python 3.10 or later is supported. The CPU example is tested with PyTorch 2.7.1 and timm 1.0.22.

### 2. Run the CPU Example

```bash
python quickstart/quickstart_smoke.py --work-dir outputs/quickstart --device cpu
```

This creates synthetic atlas masks and regional signals, computes RBF codes, trains a small model, extracts features and fits regression/classification readouts. The final step applies the source-atlas readout to a second atlas without refitting. It tests the code path using a small synthetic model, not the pretrained model's scientific performance.

Expected feature shapes:

| Output | Shape |
| --- | --- |
| Synthetic example CLS features | `32 x 32` |
| Main-model CLS feature per window | `768` |
| Main-model regional features per window | `number of ROIs x 768` |

Files are saved under the selected work directory. Full tests can be run with `python -m pytest -q`.

## Data Preparation

Provide preprocessed regional time series and an integer-labelled atlas mask in a common reference space. Signals and support codes must use the same ROI label order.

```csv
participant_id,record_id,split,atlas,signal,geometry,signal_axes,start,age
example_001,example_001_window_0,train,atlas_a,signals/example_001.npz,geometry/atlas_a.npz,roi_time,0,35
```

One row represents one window under one atlas. Atlas views of the same window share `record_id`; each participant belongs to only one of `train`, `val` or `test`.

ROI means can be extracted from an already-preprocessed 4D NIfTI:

```bash
brainleap-geometry signals --atlas data/atlas_a.nii.gz --fmri data/preprocessed_recording.nii.gz --out data/recording_atlas_a.npz
```

Registration, confound processing and time resampling precede this step. See [data preparation and normalization](docs/data.md).

## Support Encoding

BrainLEAP averages shared spatial RBFs over each ROI. The main model uses 256 anchors and 6/12/24-mm bandwidths, followed by standardization and projection to 128 dimensions.

To encode an atlas with an existing model's frozen transform:

```bash
brainleap-geometry encode --atlas data/atlas_a.nii.gz --transform checkpoints/rbf_transform.npz --out data/atlas_a_ge.npz
```

For a new training run, fit a shared transform using a geometry-training atlas list:

```bash
brainleap-geometry fit --atlas-list data/atlases.csv --support data/common_support.nii.gz --out checkpoints/rbf_transform.npz --anchors 256 --components 128
```

Keep the transform fixed when applying a trained model to another atlas. [RBF formula and fitting details](docs/geometry.md).

## Pretraining

```bash
torchrun --standalone --nproc_per_node=4 -m brainleap.training --config configs/pretrain.yaml --manifest data/main_pretrain.csv --output outputs/pretrain --device cuda
```

The main model uses 47,943 training windows. Train for 160 epochs and use the final checkpoint. Each ROI window is scaled to [-1, 1] before cropping and masking; each resulting view is then z-scored. See [training settings](docs/training.md) for the learning-rate schedule and [pretrained assets](docs/paper_reproduction.md) for access to the checkpoint and its paired RBF transform.

## Downstream Prediction

### Extract Frozen Features

```bash
brainleap-extract --config configs/brainleap.yaml --manifest data/downstream.csv --checkpoint checkpoints/brainleap.pth --output outputs/features --device cuda
```

The output contains `features.npy`, aligned `metadata.csv` and an extraction receipt. Add `--representation roi` to save contextualized regional features instead of CLS features.

Each ROI is z-scored along time: once per augmented view during pretraining and once per input window during frozen extraction. Extraction uses no random augmentation.

### Fit a Linear Readout

```bash
brainleap-probe --features outputs/features --atlas atlas_a --task regression --label-col age --output outputs/age
brainleap-probe --features outputs/features --atlas atlas_a --task classification --label-col diagnosis --output outputs/diagnosis
```

The feature scaler and readout are fitted on training data; regularization is selected on validation data. Evaluation uses the held-out test partition.

These commands illustrate frozen readouts and cross-atlas transfer. To reproduce a reported benchmark, use its specified cohort, splits, regularization grid and scoring metric.

### Transfer to Another Atlas

```bash
brainleap-predict --features outputs/target_features --readout outputs/age/readout.npz --label-col age --output outputs/transfer --split test
```

Target-atlas features are extracted using the same encoder and RBF transform. The source feature scaler and readout remain unchanged. [Detailed commands and output formats](docs/downstream.md).


## Repository Layout

```text
configs/           Main model, pretraining and synthetic example settings
src/brainleap/     Encoder, support encoding, data loaders and prediction
quickstart/        End-to-end synthetic CPU example
scripts/           Synthetic data generation
tests/             Model, geometry, readout and workflow tests
docs/              Data, model and experiment guides
```
