import copy
import json
import os
import subprocess
import sys

import pytest
import torch
import yaml
from conftest import ROOT

from brainleap.distributed import ValidationPartition, activation_checkpoint_blocks, wrap_model
from brainleap.models import BrainLEAP
from brainleap.optimization import get_params_groups_with_decay
from brainleap.utils import load_config


def test_validation_partitions_have_equal_forwards_and_no_duplicate_weight():
    records = list(range(5))
    partitions = [ValidationPartition(records, rank, 3) for rank in range(3)]
    assert [len(part) for part in partitions] == [2, 2, 2]
    valid = [item for part in partitions for item, weight in part if weight]
    assert sorted(valid) == records


def test_fsdp_cpu_fails_with_actionable_error(config):
    with pytest.raises(ValueError, match="requires CUDA"):
        wrap_model(BrainLEAP(config), "fsdp", 2, torch.device("cpu"))


def test_checkpoint_wrappers_preserve_model_state_keys(config):
    model = BrainLEAP(config)
    before = set(model.state_dict())
    activation_checkpoint_blocks(model)
    assert set(model.state_dict()) == before


def test_layerwise_learning_rates_and_no_decay(config):
    model = BrainLEAP(config)
    groups = get_params_groups_with_decay(model, .05, layer_decay=.9)
    assert len({group["lr_scale"] for group in groups}) > 1
    assert sum(len(group["params"]) for group in groups) == sum(1 for p in model.parameters() if p.requires_grad)
    for group in groups:
        assert group["weight_decay"] == .05 * group["wd_multiplier"]
        assert 0 < group["lr_scale"] <= 1
    by_id = {id(param): group for group in groups for param in group["params"]}
    assert by_id[id(model.backbone.patch_geom_proj[1].weight)]["lr_scale"] == 1
    assert by_id[id(model.backbone.reg_token)]["lr_scale"] == 1
    assert by_id[id(model.backbone.reg_token)]["wd_multiplier"] == 1
    assert by_id[id(model.backbone.patch_embed.proj.weight)]["lr_scale"] == pytest.approx(
        .9 ** (len(model.backbone.blocks) + 1))
    named = dict(model.named_parameters())
    for name in ("backbone.patch_geom_proj.0.weight", "proj.0.model.1.weight", "proj.0.model.4.weight"):
        assert by_id[id(named[name])]["wd_multiplier"] == 1, name
    for name in ("backbone.pos_embed", "backbone.cls_token", "backbone.patch_geom_proj.0.bias"):
        assert by_id[id(named[name])]["wd_multiplier"] == 0, name
    final_norm = model.backbone.norm.weight
    assert next(group["lr_scale"] for group in groups if any(p is final_norm for p in group["params"])) == 1


def test_fsdp_local_views_keep_original_weight_decay_semantics(config):
    model = BrainLEAP(config)
    weight = model.backbone.patch_embed.proj.weight
    weight.data = weight.data.reshape(-1)
    groups = get_params_groups_with_decay(model, .05, layer_decay=.9)
    group = next(group for group in groups if any(p is weight for p in group["params"]))
    assert group["wd_multiplier"] == 1 and group["weight_decay"] == .05


def test_main_recipe_uses_160_epochs_and_original_cosine_horizon():
    cfg = load_config(ROOT / "configs/pretrain.yaml")
    assert cfg["model"]["size"] == "base" and cfg["optim"]["epochs"] == 160 and cfg["optim"]["schedule_epochs"] == 400
    assert cfg["distributed"]["strategy"] == "fsdp"
    assert cfg["data"]["expected_train_records"] == 47943
    assert cfg["data"]["expected_atlases_per_record"] == 6
    assert "selection" not in cfg["checkpoint"]


def test_accumulation_epoch_boundary_resume_keeps_schedule(synthetic, tmp_path):
    cfg = copy.deepcopy(load_config(ROOT / "configs/smoke.yaml"))
    cfg["optim"].update(epochs=2, accumulation_steps=2, layerwise_decay=.9)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    base = [sys.executable, "-m", "brainleap.training", "--config", str(path),
            "--manifest", str(synthetic / "manifest.csv"), "--output", str(out), "--device", "cpu"]
    for extra in (["--stop-after-epoch", "0"], ["--resume", str(out / "last.pth")]):
        result = subprocess.run(base + extra, env=env, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (out / "selected_checkpoint.json").exists() == ("--resume" in extra)
    checkpoint = torch.load(out / "last.pth", weights_only=True)
    run = json.loads((out / "run.json").read_text())
    assert checkpoint["epoch"] == 1
    assert checkpoint["global_step"] == checkpoint["planned_steps"] == run["planned_steps"]
    assert run["effective_batch_size"] == cfg["data"]["batch_size"] * 2
