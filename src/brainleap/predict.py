"""Apply a fitted source-atlas scaler and readout to frozen target-atlas features."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .probe import apply_readout, evaluate
from .utils import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--readout", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label-col", default="label")
    parser.add_argument(
        "--split", choices=["train", "val", "test", "all"], default="test"
    )
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Prediction output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(args.features)
    x = np.load(directory / "features.npy", allow_pickle=False)
    meta = pd.read_csv(
        directory / "metadata.csv", dtype={"participant_id": str, "record_id": str}
    )
    if len(meta) != len(x):
        raise ValueError("Features and metadata are not aligned")
    if args.split != "all":
        if "split" not in meta:
            raise ValueError(
                "Metadata needs split; use --split all for unlabeled inference"
            )
        mask = meta.split.eq(args.split).to_numpy()
        x, meta = x[mask], meta[mask].reset_index(drop=True)
    if not len(meta):
        raise ValueError("No records selected for inference")
    prediction, probabilities = apply_readout(args.readout, x)
    meta["prediction"] = prediction
    if probabilities is not None:
        with np.load(args.readout, allow_pickle=False) as archive:
            classes = archive["classes"].copy()
        for index, label in enumerate(classes):
            meta[f"probability_{label}"] = probabilities[:, index]
    meta.to_csv(output / "predictions.csv", index=False)
    report = {
        "n_predictions": len(x),
        "split": args.split,
        "source_scaler_and_head": "unchanged",
    }
    with np.load(args.readout, allow_pickle=False) as archive:
        task = json.loads(str(archive["metadata_json"]))["task"]
    if args.label_col in meta and meta[args.label_col].notna().all():
        report["metrics"] = evaluate(
            task, meta[args.label_col].to_numpy(), prediction, probabilities
        )
    save_json(output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
