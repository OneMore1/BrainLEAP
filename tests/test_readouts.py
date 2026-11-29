import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from brainleap.probe import apply_readout, fit_probe


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_probe_train_only_scaler_and_saved_predictions(tmp_path, task):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(48, 6))
    x[36:] += 10
    y = (
        x[:, 0] * 2 + 0.1 * rng.normal(size=48)
        if task == "regression"
        else np.arange(48) % 2
    )
    cache = tmp_path / "features"
    cache.mkdir()
    np.save(cache / "features.npy", x)
    meta = pd.DataFrame(
        {
            "participant_id": [f"fake_{i}" for i in range(48)],
            "record_id": [f"window_{i}" for i in range(48)],
            "atlas": "a",
            "split": ["train"] * 30 + ["val"] * 6 + ["test"] * 12,
            "label": y,
        }
    )
    meta.to_csv(cache / "metadata.csv", index=False)
    output = tmp_path / "head"
    report = fit_probe(cache, output, task)
    assert report["n_test"] == 12
    with np.load(output / "readout.npz") as head:
        np.testing.assert_allclose(head["scaler_mean"], x[:30].mean(0))
    prediction, _ = apply_readout(output / "readout.npz", x[36:])
    saved = pd.read_csv(output / "test_predictions.csv")
    if task == "regression":
        np.testing.assert_allclose(prediction, saved.prediction, atol=1e-10)
    else:
        np.testing.assert_array_equal(prediction, saved.prediction.astype(str))


def test_multiclass_readout_numpy_parity(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 4))
    y = np.arange(30) % 3
    model = LogisticRegression(max_iter=1000).fit(x, y)
    file = tmp_path / "head.npz"
    np.savez(
        file,
        scaler_mean=np.zeros(4),
        scaler_scale=np.ones(4),
        coef=model.coef_,
        intercept=model.intercept_,
        classes=model.classes_.astype(str),
        metadata_json=json.dumps({"task": "classification"}),
    )
    predictions, probabilities = apply_readout(file, x)
    np.testing.assert_array_equal(predictions, model.predict(x).astype(str))
    np.testing.assert_allclose(probabilities, model.predict_proba(x), atol=1e-12)
