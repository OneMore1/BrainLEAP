"""Extract frozen CLS or time-pooled ROI features from atlas time series."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_encoder
from .data import AtlasDataset, collate_samples, read_manifest
from .utils import load_config, move_batch, save_json


def extract_features(
    config,
    manifest,
    checkpoint,
    output,
    device="cpu",
    batch_size=8,
    representation="cls",
    expected_sha256=None,
    trust_checkpoint=False,
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Extraction output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    table = read_manifest(manifest)
    if table.empty:
        raise ValueError("Manifest has no records")
    expected_transform = config.get("data", {}).get("transform_id")
    if expected_transform:
        for path in table.geometry.unique():
            if Path(path).suffix != ".npz":
                raise ValueError("Encode the atlas with the paired RBF transform before extraction")
            with np.load(path, allow_pickle=False) as archive:
                if "transform_id" not in archive or archive["transform_id"].item() != expected_transform:
                    raise ValueError("Geometry does not identify the paired RBF transform; encode the atlas again")
    encoder, receipt = load_encoder(
        checkpoint, config, device, expected_sha256, trust_checkpoint
    )
    window = int(config.get("data", {}).get("window", 200))
    patch_time = int(config.get("model", {}).get("patch_size", [1, 40])[1])
    arrays = np.empty((len(table), encoder.embed_dim), dtype=np.float32)
    batches = []
    for _, group in table.groupby("atlas", sort=False):
        indices = group.index.to_numpy()
        batches.extend(
            indices[start : start + batch_size]
            for start in range(0, len(indices), batch_size)
        )
    for indices in batches:
        rows = table.loc[indices]
        dataset = AtlasDataset(rows, window)
        batch = collate_samples([dataset[i] for i in range(len(dataset))], patch_time)
        batch = move_batch(batch, device)
        with torch.inference_mode():
            if representation == "cls":
                values = encoder(batch)
            elif representation == "roi":
                tokens, grid = encoder.forward_tokens(batch, return_grid=True)
                values = tokens.reshape(len(rows), int(grid[0]), int(grid[1]), -1).mean(
                    dim=2
                )
            else:
                raise ValueError("representation must be cls or roi")
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite features")
        if representation == "cls":
            arrays[indices] = values.cpu().numpy().astype(np.float32)
        else:
            for local_index, row_index in enumerate(indices):
                count = int(batch["roi_valid_mask"][local_index].sum())
                np.save(
                    output / f"roi_{row_index:06d}.npy",
                    values[local_index, :count].cpu().numpy().astype(np.float32),
                )
    if representation == "cls":
        np.save(output / "features.npy", arrays)
    table.to_csv(output / "metadata.csv", index=False)
    receipt.update(
        {
            "representation": representation,
            "n_rows": len(table),
            "feature_dim": encoder.embed_dim,
            "window": window,
            "normalization": "direct_zscore",
            "transform_id": expected_transform,
        }
    )
    save_json(output / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["config", "manifest", "checkpoint", "output"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--representation", choices=["cls", "roi"], default="cls")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()
    receipt = extract_features(
        load_config(args.config),
        args.manifest,
        args.checkpoint,
        args.output,
        args.device,
        args.batch_size,
        args.representation,
        args.expected_sha256,
        args.trust_checkpoint,
    )
    print(receipt)


if __name__ == "__main__":
    main()
