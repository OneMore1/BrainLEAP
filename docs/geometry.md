# RBF Spatial-Support Encoding

Geometry embeddings (GE) describe atlas masks, not fMRI activity. For anchor `a_k`, bandwidth `sigma` and voxel coordinate `v`:

```text
phi_(sigma,k)(v) = exp(-||v - a_k||^2 / (2 sigma^2))
c_(i,sigma,k) = mean_(v in ROI_i) phi_(sigma,k)(v)
```

The reference basis uses 256 anchors and bandwidths 6, 12 and 24 mm, producing 768 responses per ROI. Feature order is bandwidth-major, anchor-minor. Voxel coordinates come from the atlas affine. Raw mean responses are not sum pooled, L2-normalized or whitened.

## Fit a Basis for a New Training Run

Prepare `data/atlases.csv`:

```csv
atlas,mask,fit
atlas_a,atlas_a.nii.gz,train
atlas_b,atlas_b.nii.gz,train
heldout_atlas,heldout_atlas.nii.gz,false
```

Then:

```bash
brainleap-geometry fit --atlas-list data/atlases.csv --support data/common_support.nii.gz --out weights/rbf_transform.npz --anchors 256 --components 128 --max-rois 200 --seed 42
brainleap-geometry encode --atlas data/atlas_a.nii.gz --transform weights/rbf_transform.npz --out data/atlas_a_ge.npz
brainleap-geometry encode --atlas data/heldout_atlas.nii.gz --transform weights/rbf_transform.npz --out data/heldout_atlas_ge.npz
```

Only rows marked `train`, `true`, `yes` or `1` enter fitting. Without a `fit` column, every listed atlas enters fitting. The initial FPS anchor is the support voxel nearest the support centroid; subsequent anchors maximize distance to the existing set. At most 200 ROI responses per training atlas enter pooled feature standardization and PCA, selected with the supplied seed.

The fitted transform contains:

```text
anchors          [256,3], mm
bandwidths       [3], mm
scaler_mean      [768]
scaler_std       [768], population SD, floor 1e-8
pca_components   [128,768]
pca_mean         [768]
metadata_json    basis settings, fit-atlas names and selected ROI IDs
```

Projection is `(((c - scaler_mean) / scaler_std) - pca_mean) @ pca_components.T`.

## Use an Existing Checkpoint

**Use exactly the RBF transform associated with the checkpoint.** Do not regenerate anchors or refit standardization/PCA when changing atlas. The reference preparation used a 19-atlas geometry library with at most 200 sampled ROIs per atlas; recreating the count without identical masks, sampled ROIs and transform arrays does not recreate the trained input coordinates. Publish the frozen transform beside the weights, not inside the Git source repository.

Existing arrays may be converted without refitting:

```bash
brainleap-geometry import-legacy --anchors weights/anchors.npy --scaler-mean weights/scaler_mean.npy --scaler-std weights/scaler_std.npy --pca-components weights/pca_components.npy --out weights/rbf_transform.npz
```

This import assumes the original three-bandwidth ordering and a zero PCA-centering vector, matching the archived direct projection formula. If your transform stores a nonzero PCA mean, retain it in the unified transform instead of using this import.

Output codes include sorted positive `label_ids`. Save these IDs with regional signals so row correspondence is checkable. Previously generated arrays remain readable.

## Extract Regional Means

```bash
brainleap-geometry signals --atlas data/atlas_a.nii.gz --fmri data/preprocessed_recording.nii.gz --out data/recording_atlas_a.npz
```

This command applies the same ROI label order to fMRI means and records it in the output. It does not perform fMRI preprocessing. The atlas used for geometry and its resampled signal-extraction version must represent the same spatial regions.

For disjoint regions, raw mean responses compose as a volume-weighted mean. This property is tested before standardization/PCA; it is not a claim that normalized retrieval similarities compose linearly.
