"""Opt-in integration test on two reserved GPUs, using synthetic data only."""

import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

from brainleap.models import BrainLEAP
from conftest import ROOT


@pytest.mark.skipif(os.getenv("BRAINLEAP_TEST_CUDA") != "1", reason="requires two reserved CUDA devices")
def test_fsdp_fp16_resume(synthetic, tmp_path, config):
    assert torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available()
    config["distributed"] = {"strategy": "fsdp", "activation_checkpointing": True}
    config["data"]["batch_size"] = 2
    # Allow dynamic FP16 scaling to settle before requiring a nonempty optimizer.
    config["optim"].update(epochs=6, accumulation_steps=2, amp=True, amp_dtype="float16")
    cfg = tmp_path / "train.yaml"
    cfg.write_text(yaml.safe_dump(config))
    output = tmp_path / "run"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
           "-m", "brainleap.training", "--config", str(cfg), "--manifest", str(synthetic / "manifest.csv"),
           "--output", str(output), "--device", "cuda"]
    saved_update_count = 0
    for extra, epoch in [(["--stop-after-epoch", "4"], 4), (["--resume", str(output / "last.pth")], 5)]:
        proc = subprocess.run(cmd + extra, env=env, capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        state = torch.load(output / "last.pth", map_location="cpu", weights_only=True)
        assert state["epoch"] == epoch and state["global_step"] == (epoch + 1) * 3
        assert state["optimizer_state_dict"]["state"] and state["scaler_state_dict"]["scale"] > 0
        metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
        assert [row["epoch"] for row in metrics] == list(range(epoch + 1))
        updates = sum(row["optimizer_updates_this_epoch"] for row in metrics)
        assert updates > saved_update_count
        assert updates + sum(row["skipped_updates_this_epoch"] for row in metrics) == state["global_step"]
        moments = state["optimizer_state_dict"]["state"].values()
        assert max(int(s["step"]) for s in moments) == updates
        assert all(torch.isfinite(s["exp_avg"]).all() and torch.isfinite(s["exp_avg_sq"]).all() for s in moments)
        weights = state["model_state_dict"]["backbone.patch_embed.proj.weight"]
        if saved_update_count:
            assert not torch.equal(weights, previous_weights)
        saved_update_count, previous_weights = updates, weights
        BrainLEAP(config).load_state_dict(state["model_state_dict"], strict=True)
        selected_path = output / "selected_checkpoint.json"
        if epoch < config["optim"]["epochs"] - 1:
            assert not selected_path.exists()
        else:
            selected = json.loads(selected_path.read_text())
            assert selected["epoch"] == epoch and (output / selected["file"]).is_file()
    assert state["global_step"] == state["planned_steps"]
