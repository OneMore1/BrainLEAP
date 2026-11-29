import json
import os
import subprocess
import sys

import numpy as np
from conftest import ROOT


def run(module, *args):
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    command = [sys.executable, "-m", module, *map(str, args)]
    completed = subprocess.run(
        command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def test_end_to_end_cpu(synthetic, tmp_path):
    config = ROOT / "configs/smoke.yaml"
    train = tmp_path / "train"
    run(
        "brainleap.training",
        "--config",
        config,
        "--manifest",
        synthetic / "manifest.csv",
        "--output",
        train,
        "--device",
        "cpu",
        "--max-steps",
        "4",
    )
    chosen = json.loads((train / "selected_checkpoint.json").read_text())
    assert chosen["policy"] == "last" and not (train / "best.pth").exists()
    selected = train / chosen["file"]
    assert selected.is_file()
    for atlas in ["a", "b"]:
        run(
            "brainleap.extract",
            "--config",
            config,
            "--manifest",
            synthetic / f"atlas_{atlas}.csv",
            "--checkpoint",
            selected,
            "--output",
            tmp_path / f"features_{atlas}",
            "--device",
            "cpu",
        )
        assert np.load(tmp_path / f"features_{atlas}" / "features.npy").shape == (
            32,
            32,
        )
    for task, column in [("regression", "age"), ("classification", "label")]:
        head = tmp_path / task
        run(
            "brainleap.probe",
            "--features",
            tmp_path / "features_a",
            "--task",
            task,
            "--label-col",
            column,
            "--output",
            head,
        )
        target = tmp_path / f"transfer_{task}"
        run(
            "brainleap.predict",
            "--features",
            tmp_path / "features_b",
            "--readout",
            head / "readout.npz",
            "--label-col",
            column,
            "--output",
            target,
        )
        report = json.loads((target / "summary.json").read_text())
        assert report["n_predictions"] == 6 and report["split"] == "test"
    run(
        "brainleap.extract",
        "--config",
        config,
        "--manifest",
        synthetic / "atlas_a.csv",
        "--checkpoint",
        selected,
        "--output",
        tmp_path / "roi",
        "--device",
        "cpu",
        "--representation",
        "roi",
    )
    assert np.load(tmp_path / "roi" / "roi_000000.npy").shape == (8, 32)
