"""Fit train-only linear readouts and select regularization using validation data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from .utils import save_json


def load_features(directory, atlas=None):
    directory = Path(directory)
    values = np.load(directory / "features.npy", allow_pickle=False)
    metadata = pd.read_csv(
        directory / "metadata.csv", dtype={"participant_id": str, "record_id": str}
    )
    if (
        values.ndim != 2
        or len(values) != len(metadata)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Feature/metadata rows are incomplete or non-finite")
    if atlas is not None:
        mask = metadata.atlas.eq(atlas).to_numpy()
        values, metadata = values[mask], metadata[mask].reset_index(drop=True)
        if not len(metadata):
            raise ValueError("Requested atlas has no feature rows")
    if metadata.atlas.nunique() != 1:
        raise ValueError("Select one atlas with --atlas for this readout")
    if metadata.groupby("participant_id").split.nunique().max() > 1:
        raise ValueError("Participant split overlap")
    return values, metadata


def evaluate(task, truth, prediction, probabilities=None):
    if task == "regression":
        truth = np.asarray(truth, dtype=float)
        result = {
            "mae": float(mean_absolute_error(truth, prediction)),
            "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        }
        if np.std(truth) > 0 and np.std(prediction) > 0:
            result["pearson_r"] = float(np.corrcoef(truth, prediction)[0, 1])
        return result
    truth, prediction = (
        np.asarray(truth).astype(str),
        np.asarray(prediction).astype(str),
    )
    result = {
        "weighted_f1": float(f1_score(truth, prediction, average="weighted")),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
    }
    if (
        probabilities is not None
        and probabilities.shape[1] == 2
        and len(np.unique(truth)) == 2
    ):
        result["auc"] = float(roc_auc_score(truth, probabilities[:, 1]))
    return result


def fit_probe(features, output, task, label_col="label", atlas=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Readout output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    x, meta = load_features(features, atlas)
    if label_col not in meta or meta[label_col].isna().any():
        raise ValueError("Missing downstream labels")
    train, val, test = [
        meta.split.eq(split).to_numpy() for split in ["train", "val", "test"]
    ]
    if not all(mask.any() for mask in [train, val, test]):
        raise ValueError("All three partitions are required")
    y = (
        meta[label_col].to_numpy(float)
        if task == "regression"
        else meta[label_col].astype(str).to_numpy()
    )
    if task == "classification" and len(np.unique(y[train])) < 2:
        raise ValueError("Training needs at least two classes")
    scaler = StandardScaler().fit(x[train])
    transformed = scaler.transform(x)
    best = None
    grid = (
        [0.01, 0.1, 1, 10, 100, 1000]
        if task == "regression"
        else [0.001, 0.01, 0.1, 1, 10, 100]
    )
    trials = []
    for value in grid:
        head = (
            Ridge(alpha=value, solver="svd")
            if task == "regression"
            else LogisticRegression(
                C=value,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=5000,
                random_state=42,
            )
        )
        head.fit(transformed[train], y[train])
        predicted = head.predict(transformed[val])
        score = (
            mean_absolute_error(y[val], predicted)
            if task == "regression"
            else f1_score(y[val], predicted, average="weighted")
        )
        trials.append({"parameter": value, "validation_score": float(score)})
        key = (float(score) if task == "regression" else -float(score), value)
        if best is None or key < best[0]:
            best = (key, head)
    head = best[1]
    prediction = head.predict(transformed[test])
    probabilities = (
        head.predict_proba(transformed[test]) if task == "classification" else None
    )
    report = {
        "task": task,
        "train_atlas": str(meta.atlas.iloc[0]),
        "n_train": int(train.sum()),
        "n_val": int(val.sum()),
        "n_test": int(test.sum()),
        "feature_dim": x.shape[1],
        "selected_parameter": best[0][1],
        "validation_selection": "MAE minimum"
        if task == "regression"
        else "weighted F1 maximum",
        "fit_scope": "training only; validation not refitted",
        "trials": trials,
        "test_metrics": evaluate(task, y[test], prediction, probabilities),
    }
    np.savez_compressed(
        output / "readout.npz",
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coef=head.coef_,
        intercept=np.asarray(head.intercept_),
        classes=head.classes_.astype(str)
        if task == "classification"
        else np.array([], dtype=str),
        metadata_json=json.dumps(
            {key: report[key] for key in ["task", "train_atlas", "feature_dim"]}
        ),
    )
    predicted_meta = meta[test].copy()
    predicted_meta["prediction"] = prediction
    if probabilities is not None:
        for index, label in enumerate(head.classes_):
            predicted_meta[f"probability_{label}"] = probabilities[:, index]
    predicted_meta.to_csv(output / "test_predictions.csv", index=False)
    save_json(output / "metrics.json", report)
    return report


def apply_readout(path, features):
    with np.load(path, allow_pickle=False) as archive:
        task = json.loads(str(archive["metadata_json"]))["task"]
        features = np.asarray(features)
        if not np.isfinite(features).all():
            raise ValueError("Readout inputs must be finite")
        if features.ndim != 2 or features.shape[1] != len(archive["scaler_mean"]):
            raise ValueError("Readout feature dimension mismatch")
        decision = (
            (features - archive["scaler_mean"]) / archive["scaler_scale"]
        ) @ archive["coef"].T + archive["intercept"]
        if task == "regression":
            return decision, None
        classes = archive["classes"]
        if len(classes) == 2:
            positive = expit(decision.reshape(-1))
            probabilities = np.column_stack([1 - positive, positive])
        else:
            probabilities = softmax(decision, axis=1)
        return classes[probabilities.argmax(axis=1)], probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--task", choices=["regression", "classification"], required=True
    )
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--atlas")
    args = parser.parse_args()
    print(
        json.dumps(
            fit_probe(
                args.features, args.output, args.task, args.label_col, args.atlas
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
