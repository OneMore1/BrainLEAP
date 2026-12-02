# Pretrained model and geometry transform

The main model uses 128-dimensional RBF support encodings, a 12-block transformer and a 768-dimensional window representation. The downstream checkpoint is the snapshot after 160 epochs (zero-based epoch 159).

## Download the model files

The model distribution channel is [GitHub Releases](https://github.com/OneMore1/BrainLEAP/releases). The v0.1.0 model release is being prepared; a draft is not a published download. When published, open **Assets** and download the two files below, not the automatically generated source ZIP or tarball. The CPU quickstart runs without either file.

| File | Purpose |
| --- | --- |
| `brainleap.pth` | Pretrained encoder weights |
| `rbf_transform.npz` | Paired RBF anchors and bandwidths, scaler mean and standard deviation, PCA mean and components |

Place both files under `checkpoints/`. Use the downloaded checkpoint without re-saving it: the official inference configuration verifies its file checksum. The code licence applies to the source, not the weights, participant data or third-party atlases.

Encode each atlas using the supplied transform. The reference inference configuration checks the transform identity recorded in the geometry file. This uses the numerical arrays, not NPZ metadata or ZIP compression. When training your own model, use its own configuration and paired transform.

See the [training guide](training.md) for the training recipe and the [downstream guide](downstream.md) for extraction and linear readouts.
