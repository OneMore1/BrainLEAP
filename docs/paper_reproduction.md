# Pretrained model and geometry transform

The main model uses 128-dimensional RBF support encodings, a 12-block transformer and a 768-dimensional window representation. The downstream checkpoint is the snapshot after 160 epochs (zero-based epoch 159).

## Download the model files

Get the following files from [OneMore1/BrainLEAP on Hugging Face](https://huggingface.co/OneMore1/BrainLEAP/tree/8e95123cc153329ff7fc79e2e73799653071e1fa). The CPU quickstart does not require either file.

| File | Purpose |
| --- | --- |
| [brainleap.pth](https://huggingface.co/OneMore1/BrainLEAP/resolve/8e95123cc153329ff7fc79e2e73799653071e1fa/brainleap.pth) | Pretrained encoder weights |
| [rbf_transform.npz](https://huggingface.co/OneMore1/BrainLEAP/resolve/8e95123cc153329ff7fc79e2e73799653071e1fa/rbf_transform.npz) | Paired RBF anchors and bandwidths, scaler mean and standard deviation, PCA mean and components |

Place both files under `checkpoints/`. Use the downloaded checkpoint without re-saving it: the official inference configuration verifies its file checksum. The code licence applies to the source, not the weights, participant data or third-party atlases.

Encode each atlas using the supplied transform. The reference inference configuration checks the transform identity recorded in the geometry file. This uses the numerical arrays, not NPZ metadata or ZIP compression. When training your own model, use its own configuration and paired transform.

See the [training guide](training.md) for the training recipe and the [downstream guide](downstream.md) for extraction and linear readouts.
