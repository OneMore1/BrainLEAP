"""Compute shared multiscale RBF spatial-support descriptions from atlas masks."""

import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def labelled_mask(path):
    image = nib.load(str(path))
    values = np.asarray(image.dataobj)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("Expected a finite 3D atlas")
    labels = np.rint(values).astype(np.int64)
    if not np.allclose(values, labels) or labels.min() < 0:
        raise ValueError("Atlas labels must be nonnegative integers")
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if not len(ids):
        raise ValueError("Atlas has no regions")
    return image, labels, ids


def fps_anchors(coordinates, count):
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if count < 1 or not np.isfinite(coordinates).all():
        raise ValueError("Anchor count must be positive and coordinates finite")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or len(coordinates) < count:
        raise ValueError("Support must contain at least n_anchors points")
    first = int(np.argmin(((coordinates - coordinates.mean(axis=0)) ** 2).sum(axis=1)))
    selected = [first]
    distances = ((coordinates - coordinates[first]) ** 2).sum(axis=1)
    for _ in range(1, count):
        index = int(np.argmax(distances))
        selected.append(index)
        distances = np.minimum(
            distances, ((coordinates - coordinates[index]) ** 2).sum(axis=1)
        )
    return coordinates[selected].copy()


def anchors_from_support(path, count=256):
    image = nib.load(str(path))
    support = np.asarray(image.dataobj)
    if support.ndim != 3 or not np.isfinite(support).all():
        raise ValueError("Support mask must be finite and 3D")
    coordinates = nib.affines.apply_affine(image.affine, np.argwhere(support > 0))
    return fps_anchors(coordinates, count)


def raw_codes(path, anchors, bandwidths=(6.0, 12.0, 24.0), chunk_size=4096):
    image, labels, ids = labelled_mask(path)
    anchors = np.asarray(anchors, dtype=np.float32)
    bandwidths = np.asarray(bandwidths, dtype=np.float32)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 3
        or not len(anchors)
        or bandwidths.ndim != 1
        or not len(bandwidths)
        or np.any(bandwidths <= 0)
        or not np.isfinite(anchors).all()
        or not np.isfinite(bandwidths).all()
    ):
        raise ValueError("Invalid RBF basis")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    codes = np.empty((len(ids), len(anchors) * len(bandwidths)), dtype=np.float32)
    for row, label in enumerate(ids):
        voxels = np.argwhere(labels == label)
        sums = np.zeros((len(bandwidths), len(anchors)), dtype=np.float64)
        for start in range(0, len(voxels), chunk_size):
            xyz = nib.affines.apply_affine(
                image.affine, voxels[start : start + chunk_size]
            ).astype(np.float32)
            d2 = ((xyz[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)
            for index, sigma in enumerate(bandwidths):
                sums[index] += np.exp(-d2 / (2 * sigma * sigma)).sum(
                    axis=0, dtype=np.float64
                )
        codes[row] = (sums / len(voxels)).reshape(-1)
    return codes, ids


def save_transform(
    path, anchors, bandwidths, mean, std, components, pca_mean, metadata
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        anchors=np.asarray(anchors, np.float32),
        bandwidths=np.asarray(bandwidths, np.float32),
        scaler_mean=np.asarray(mean, np.float32),
        scaler_std=np.asarray(std, np.float32),
        pca_components=np.asarray(components, np.float32),
        pca_mean=np.asarray(pca_mean, np.float32),
        metadata_json=json.dumps(metadata),
    )


def load_transform(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    required = [
        "anchors",
        "bandwidths",
        "scaler_mean",
        "scaler_std",
        "pca_components",
        "pca_mean",
    ]
    if any(key not in result for key in required):
        raise ValueError("Incomplete geometry transform")
    if any(not np.isfinite(result[key]).all() for key in required):
        raise ValueError("Non-finite transform")
    if result["anchors"].ndim != 2 or result["anchors"].shape[1] != 3:
        raise ValueError("Invalid anchor dimensions")
    if result["bandwidths"].ndim != 1 or np.any(result["bandwidths"] <= 0):
        raise ValueError("Invalid bandwidths")
    dimension = len(result["anchors"]) * len(result["bandwidths"])
    if result["scaler_mean"].shape != (dimension,) or result["scaler_std"].shape != (
        dimension,
    ):
        raise ValueError("RBF standardization dimension mismatch")
    if np.any(result["scaler_std"] <= 0) or not np.isfinite(result["scaler_std"]).all():
        raise ValueError("Standard deviations must be finite and positive")
    if (
        result["pca_components"].ndim != 2
        or result["pca_components"].shape[1] != dimension
    ):
        raise ValueError("PCA basis dimension mismatch")
    if result["pca_mean"].shape != (dimension,):
        raise ValueError("PCA centring dimension mismatch")
    return result


def transform_id(transform):
    digest = hashlib.sha256()
    for key in ("anchors", "bandwidths", "scaler_mean", "scaler_std", "pca_components", "pca_mean"):
        value = np.ascontiguousarray(transform[key], dtype="<f8")
        digest.update(f"{key}:{value.shape}:".encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def apply_transform(raw, transform):
    standardized = (raw - transform["scaler_mean"]) / transform["scaler_std"]
    return (
        (standardized - transform["pca_mean"]) @ transform["pca_components"].T
    ).astype(np.float32)


def fit_geometry(
    atlas_list,
    support,
    out,
    n_anchors=256,
    n_components=128,
    max_rois=200,
    seed=42,
    bandwidths=(6.0, 12.0, 24.0),
):
    atlas_list = Path(atlas_list)
    table = pd.read_csv(atlas_list)
    if not {"atlas", "mask"}.issubset(table.columns):
        raise ValueError("Atlas list needs atlas,mask columns")
    if "fit" in table:
        table = table[
            table["fit"].astype(str).str.lower().isin(["1", "true", "yes", "train"])
        ]
    if table.empty:
        raise ValueError("No geometry-fit atlases selected")
    anchors = anchors_from_support(support, n_anchors)
    rng = np.random.default_rng(seed)
    banks, records = [], []
    for item in table.itertuples():
        mask = Path(item.mask)
        if not mask.is_absolute():
            mask = atlas_list.parent / mask
        raw, ids = raw_codes(mask, anchors, bandwidths)
        chosen = rng.choice(len(raw), min(max_rois, len(raw)), replace=False)
        banks.append(raw[chosen])
        records.append(
            {
                "atlas": str(item.atlas),
                "n_rois": len(ids),
                "sampled_label_ids": ids[chosen].tolist(),
            }
        )
    fit_bank = np.concatenate(banks).astype(np.float64)
    if n_components > min(fit_bank.shape):
        raise ValueError("Too few fit ROIs for requested PCA dimension")
    mean = fit_bank.mean(axis=0)
    std = np.maximum(fit_bank.std(axis=0, ddof=0), 1e-8)
    normalized = (fit_bank - mean) / std
    pca = PCA(n_components=n_components, svd_solver="full").fit(normalized)
    metadata = {
        "method": "RBF mean responses; pooled feature standardization; PCA",
        "seed": seed,
        "n_anchors": n_anchors,
        "n_components": n_components,
        "n_fit_rois": len(fit_bank),
        "feature_order": "bandwidth-major, anchor-minor",
        "bandwidths_mm": list(bandwidths),
        "fit_atlases": records,
    }
    save_transform(
        out, anchors, bandwidths, mean, std, pca.components_, pca.mean_, metadata
    )
    return metadata


def encode_atlas(atlas, transform_path, out):
    transform = load_transform(transform_path)
    raw, ids = raw_codes(atlas, transform["anchors"], transform["bandwidths"])
    codes = apply_transform(raw, transform)
    if not np.isfinite(codes).all():
        raise ValueError("Non-finite support codes")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        codes=codes,
        label_ids=ids,
        raw_rbf=raw,
        transform_id=transform_id(transform),
    )
    return {"n_rois": len(ids), "geometry_dim": codes.shape[1], "out": str(out)}


def extract_roi_means(atlas, fmri, out):
    image = nib.load(str(fmri))
    if len(image.shape) != 4:
        raise ValueError("fMRI must be preprocessed 4D data")
    atlas_image, _, ids = labelled_mask(atlas)
    if atlas_image.shape != image.shape[:3] or not np.allclose(
        atlas_image.affine, image.affine
    ):
        from nibabel.processing import resample_from_to

        atlas_image = resample_from_to(
            atlas_image, (image.shape[:3], image.affine), order=0
        )
    labels = np.rint(np.asarray(atlas_image.dataobj)).astype(int)
    values = np.asarray(image.dataobj, dtype=np.float32)
    rows = []
    for label in ids:
        support = labels == label
        if not support.any():
            raise ValueError(f"ROI {label} absent on fMRI grid")
        rows.append(values[support].mean(axis=0))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, signal=np.stack(rows), label_ids=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--atlas-list", required=True)
    fit.add_argument("--support", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--anchors", type=int, default=256)
    fit.add_argument("--components", type=int, default=128)
    fit.add_argument("--max-rois", type=int, default=200)
    fit.add_argument("--seed", type=int, default=42)
    encode = commands.add_parser("encode")
    encode.add_argument("--atlas", required=True)
    encode.add_argument("--transform", required=True)
    encode.add_argument("--out", required=True)
    legacy = commands.add_parser("import-legacy")
    for name in ["anchors", "scaler-mean", "scaler-std", "pca-components", "out"]:
        legacy.add_argument("--" + name, required=True)
    signals = commands.add_parser("signals")
    for name in ["atlas", "fmri", "out"]:
        signals.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        result = fit_geometry(
            args.atlas_list,
            args.support,
            args.out,
            args.anchors,
            args.components,
            args.max_rois,
            args.seed,
        )
    elif args.command == "encode":
        result = encode_atlas(args.atlas, args.transform, args.out)
    elif args.command == "import-legacy":
        anchors = np.load(args.anchors, allow_pickle=False)
        mean = np.load(args.scaler_mean, allow_pickle=False)
        std = np.load(args.scaler_std, allow_pickle=False)
        components = np.load(args.pca_components, allow_pickle=False)
        save_transform(
            args.out,
            anchors,
            [6, 12, 24],
            mean,
            std,
            components,
            np.zeros_like(mean),
            {
                "method": "Imported fixed RBF transform",
                "feature_order": "bandwidth-major, anchor-minor",
            },
        )
        result = {"out": args.out, "geometry_dim": len(components)}
    else:
        extract_roi_means(args.atlas, args.fmri, args.out)
        result = {"out": args.out}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
