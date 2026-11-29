"""Run BrainLEAP on synthetic atlas views from geometry to cross-atlas prediction."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_module(module, arguments, device):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    if device == "cpu":
        environment.setdefault("OMP_NUM_THREADS", "2")
        environment.setdefault("MKL_NUM_THREADS", "2")
    subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def run_demo(work_dir, device="cpu"):
    work_dir = Path(work_dir).resolve()
    if work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError("Choose an empty work directory")
    work_dir.mkdir(parents=True, exist_ok=True)
    data = work_dir / "data"
    generator = runpy.run_path(str(ROOT / "scripts/make_synthetic_demo.py"))
    generator["make_demo"](data)
    config = ROOT / "configs/smoke.yaml"
    trained = work_dir / "pretrain"
    run_module(
        "brainleap.training",
        [
            "--config",
            config,
            "--manifest",
            data / "manifest.csv",
            "--output",
            trained,
            "--device",
            device,
            "--max-steps",
            4,
        ],
        device,
    )
    for atlas in ["a", "b"]:
        run_module(
            "brainleap.extract",
            [
                "--config",
                config,
                "--manifest",
                data / f"atlas_{atlas}.csv",
                "--checkpoint",
                trained / json.loads((trained / "selected_checkpoint.json").read_text())["file"],
                "--output",
                work_dir / f"features_{atlas}",
                "--device",
                device,
            ],
            device,
        )
    source = np.load(work_dir / "features_a" / "features.npy", allow_pickle=False)
    target = np.load(work_dir / "features_b" / "features.npy", allow_pickle=False)
    if source.shape != (32, 32) or target.shape != source.shape:
        raise ValueError("Unexpected synthetic feature shapes")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite synthetic features")
    transfer_counts = {}
    for task, label in [("regression", "age"), ("classification", "label")]:
        readout = work_dir / f"readout_{task}"
        predictions = work_dir / f"transfer_{task}"
        run_module(
            "brainleap.probe",
            [
                "--features",
                work_dir / "features_a",
                "--task",
                task,
                "--label-col",
                label,
                "--output",
                readout,
            ],
            device,
        )
        run_module(
            "brainleap.predict",
            [
                "--features",
                work_dir / "features_b",
                "--readout",
                readout / "readout.npz",
                "--label-col",
                label,
                "--output",
                predictions,
            ],
            device,
        )
        report = json.loads((predictions / "summary.json").read_text(encoding="utf-8"))
        if report["n_predictions"] != 6 or report["split"] != "test":
            raise ValueError(
                "Cross-atlas evaluation must use six synthetic test records"
            )
        transfer_counts[task] = report["n_predictions"]
    summary = {
        "source_feature_shape": list(source.shape),
        "target_feature_shape": list(target.shape),
        "test_predictions": transfer_counts,
        "data": "synthetic",
        "device": device,
    }
    (work_dir / "quickstart.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="outputs/quickstart")
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    print(json.dumps(run_demo(arguments.work_dir, arguments.device), indent=2))
    print("QUICKSTART_PASS")


if __name__ == "__main__":
    main()
