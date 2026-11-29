"""Generate fictitious paired atlas views for testing, without participant data."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from brainleap.geometry import encode_atlas, fit_geometry


def make_demo(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Demo output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    xyz = np.indices((8, 8, 8))
    masks = {"atlas_a": xyz[0] + 1, "atlas_b": (xyz[1] // 2) * 2 + (xyz[2] // 4) + 1}
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(
        nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.int16), affine),
        output / "support.nii.gz",
    )
    for name, mask in masks.items():
        nib.save(
            nib.Nifti1Image(mask.astype(np.int16), affine), output / f"{name}.nii.gz"
        )
    pd.DataFrame(
        [{"atlas": name, "mask": f"{name}.nii.gz", "fit": "train"} for name in masks]
    ).to_csv(output / "atlases.csv", index=False)
    fit_geometry(
        output / "atlases.csv",
        output / "support.nii.gz",
        output / "geometry_transform.npz",
        n_anchors=8,
        n_components=4,
    )
    for name in masks:
        encode_atlas(
            output / f"{name}.nii.gz",
            output / "geometry_transform.npz",
            output / f"{name}_ge.npz",
        )
    rows = []
    time = np.linspace(0, 4 * np.pi, 40)
    for index in range(32):
        split = "train" if index < 20 else "val" if index < 26 else "test"
        label = index % 2
        age = 20 + index + float(rng.normal())
        pattern = np.sin(time)[None, None, None, :] * (1 + xyz[0][..., None] * age / 80)
        pattern = (
            pattern
            + label
            * np.cos(2 * time)[None, None, None, :]
            * (xyz[1][..., None] + 1)
            / 8
        )
        values = pattern + rng.normal(0, 0.15, size=(8, 8, 8, 40))
        for name, mask in masks.items():
            ids = np.unique(mask)
            signal = np.stack([values[mask == roi].mean(axis=0) for roi in ids]).astype(
                np.float32
            )
            filename = f"fake_{index:03d}_{name}.npz"
            np.savez_compressed(output / filename, signal=signal, label_ids=ids)
            rows.append(
                {
                    "participant_id": f"fake_{index:03d}",
                    "record_id": f"fake_{index:03d}_window_0",
                    "split": split,
                    "atlas": name,
                    "signal": filename,
                    "geometry": f"{name}_ge.npz",
                    "signal_axes": "roi_time",
                    "start": 0,
                    "age": age,
                    "label": label,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(output / "manifest.csv", index=False)
    table[table.atlas == "atlas_a"].to_csv(output / "atlas_a.csv", index=False)
    table[table.atlas == "atlas_b"].to_csv(output / "atlas_b.csv", index=False)
    return output / "manifest.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    print(make_demo(parser.parse_args().output))
