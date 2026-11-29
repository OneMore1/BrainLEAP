"""Train BrainLEAP and export the final checkpoint."""

import argparse
import json
import math
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .data import PretrainDataset, collate_samples, read_manifest
from .distributed import (
    ValidationPartition, activation_checkpoint_blocks, collate_validation, is_fsdp,
    restore_training_state, training_state, unwrap, wrap_model,
)
from .models import BrainLEAP
from .optimization import cosine_value, get_params_groups_with_decay
from .utils import load_config, move_batch, save_json, set_seed


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


@torch.no_grad()
def validate(model, loader, device):
    module = model if is_fsdp(model) else unwrap(model)
    module.eval()
    # Compute dispersion across validation records, not across CLS coordinates.
    # Float64 moments avoid cancellation for nearly constant representations.
    total = torch.zeros(2, device=device, dtype=torch.float64)
    moments = None
    for views, weights in loader:
        result = module([move_batch(view, device) for view in views], regularize=False, report_cls=True)
        weights = weights.to(device)
        cls = result["first_view_cls"].double()
        batch_moments = torch.stack(((cls * weights[:, None]).sum(0),
                                     (cls.square() * weights[:, None]).sum(0)))
        moments = batch_moments if moments is None else moments + batch_moments
        coefficient = 1 - unwrap(model).regularization_weight
        total[0] += (result["alignment_per_sample"] * weights).sum() * coefficient
        total[1] += weights.sum()
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    if total[1] == 0:
        raise ValueError("Empty validation partition")
    if dist.is_initialized():
        dist.all_reduce(moments, op=dist.ReduceOp.SUM)
    mean, second = moments / total[1]
    cls_std = (second - mean.square()).clamp_min(0).sqrt().mean()
    return float(total[0] / total[1]), float(cls_std)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--strategy", choices=("ddp", "fsdp"))
    parser.add_argument("--stop-after-epoch", type=int,
                        help="Stop after this zero-based epoch without shortening the planned LR schedule")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(
            "Output is not empty; choose a new directory or use --resume"
        )
    output.mkdir(parents=True, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl" if args.device.startswith("cuda") else "gloo")
    device = torch.device(
        f"cuda:{local_rank}" if args.device.startswith("cuda") else args.device
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed = int(config.get("seed", 42))
    set_seed(seed + rank)
    data = config.get("data", {})
    optim = config.get("optim", {})
    model = BrainLEAP(config).to(device)
    strategy = args.strategy or config.get("distributed", {}).get("strategy", "ddp")
    model = wrap_model(model, strategy, world, device)
    if config.get("distributed", {}).get("activation_checkpointing", False):
        activation_checkpoint_blocks(model)
    table = read_manifest(args.manifest)
    train_set = PretrainDataset(
        table[table.split == "train"],
        window=int(data.get("window", 200)),
        token_budget=int(data.get("token_budget", 800)),
        augment=data.get("augment", {}),
        seed=seed,
    )
    val_set = PretrainDataset(
        table[table.split == "val"],
        window=int(data.get("window", 200)),
        token_budget=int(data.get("token_budget", 800)),
        augment=data.get("augment", {}),
        seed=seed,
        deterministic=True,
    )
    if not len(train_set) or not len(val_set):
        raise ValueError("Training and validation records are required")
    for name, actual in (("expected_train_records", len(train_set)), ("expected_val_records", len(val_set))):
        if name in data and int(data[name]) != actual:
            raise ValueError(f"{name}={data[name]} differs from manifest record groups {actual}")
    if "expected_atlases_per_record" in data:
        if not (table.groupby("record_id").atlas.nunique() == int(data["expected_atlases_per_record"])).all():
            raise ValueError("Atlas coverage differs from the declared training recipe")
    batch_size = int(data.get("batch_size", 16))
    if batch_size < 2:
        raise ValueError("Projector BatchNorm requires a training batch of at least 2")
    sampler = (
        DistributedSampler(
            train_set,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )
        if world > 1
        else None
    )
    collate = partial(
        collate_samples,
        patch_time=int(config.get("model", {}).get("patch_size", [1, 40])[1]),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=int(data.get("num_workers", 0)),
        collate_fn=collate,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        ValidationPartition(val_set, rank, world),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=partial(collate_validation, patch_time=int(config.get("model", {}).get("patch_size", [1, 40])[1])),
    )
    if not len(train_loader):
        raise ValueError("Too few training records for this batch/world size")
    epochs = int(optim.get("epochs", 160))
    if {"selection", "selected_epoch"} & config.get("checkpoint", {}).keys():
        raise ValueError("Only final-epoch selection is supported; remove checkpoint selection overrides")
    accumulation = int(optim.get("accumulation_steps", 1))
    if accumulation < 1 or epochs < 1:
        raise ValueError("Epochs and accumulation steps must be positive")
    if args.stop_after_epoch is not None and not 0 <= args.stop_after_epoch < epochs:
        raise ValueError("stop-after-epoch must be within the planned epoch range")
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = epochs * steps_per_epoch
    schedule_steps = int(optim.get("schedule_epochs", epochs)) * steps_per_epoch
    if schedule_steps < total_steps:
        raise ValueError("The schedule cannot be shorter than training")
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    if total_steps < 1:
        raise ValueError("Training must contain at least one step")
    warmup = min(schedule_steps, max(50, min(1000, round(0.1 * schedule_steps))))
    peak_lr = float(optim.get("base_lr", 0.01)) * math.sqrt(batch_size * world * accumulation / 1024)
    minimum_lr = float(optim.get("min_lr", 1e-6))
    wd_start, wd_end = (
        float(optim.get("weight_decay", 0.0005)),
        float(optim.get("weight_decay_end", 0.05)),
    )
    optimizer = torch.optim.AdamW(
        get_params_groups_with_decay(unwrap(model), wd_start, layer_decay=float(optim.get("layerwise_decay", 1.0))),
        lr=peak_lr,
        betas=(0.9, 0.999),
    )
    # GradScaler can skip optimizer.step while calibrating. Track actual updates
    # separately from the global_step used for the planned LR schedule.
    applied_updates = 0
    def count_step(optimizer, args, kwargs):
        nonlocal applied_updates
        applied_updates += 1
    optimizer.register_step_post_hook(count_step)
    step, start_epoch, best = 0, 0, float("inf")
    amp_dtype = str(optim.get("amp_dtype", "bfloat16"))
    if amp_dtype not in ("float16", "bfloat16"):
        raise ValueError("amp_dtype must be float16 or bfloat16")
    use_amp = device.type == "cuda" and bool(optim.get("amp", True))
    if is_fsdp(model):
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler(enabled=use_amp and amp_dtype == "float16")
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == "float16")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("optimizer_contract") != "rbf_training_v4":
            raise ValueError("Legacy optimizer grouping is not portable; use its original trainer to resume, or load weights for extraction")
        if checkpoint.get("planned_steps", total_steps) != total_steps:
            raise ValueError("Resume must retain the checkpoint's planned LR step budget")
        if checkpoint["schedule_steps"] != schedule_steps:
            raise ValueError("Resume must retain the learning-rate horizon")
        restore_training_state(model, optimizer, checkpoint)
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        step, start_epoch, best = (
            checkpoint["global_step"],
            checkpoint["epoch"] + 1,
            checkpoint["best_validation_loss"],
        )
    if rank == 0:
        save_json(output / "config.resolved.json", config)
        save_json(
            output / "run.json",
            {
                "train_records": len(train_set),
                "val_records": len(val_set),
                "epochs": epochs,
                "planned_steps": total_steps,
                "world_size": world,
                "batch_per_device": batch_size,
                "accumulation_steps": accumulation,
                "effective_batch_size": batch_size * world * accumulation,
                "strategy": strategy,
                "activation_checkpointing": bool(config.get("distributed", {}).get("activation_checkpointing", False)),
                "amp_dtype": amp_dtype if use_amp else None,
                "peak_lr": peak_lr,
                "selection_policy": "last",
                "schedule_steps": schedule_steps,
                "validation_metric": "weighted_inv_loss",
                "seed": seed,
            },
        )
    try:
        validation_frequency = int(config.get("validation", {}).get("frequency", 1))
        save_every = int(config.get("checkpoint", {}).get("save_every_epochs", 1))
        if validation_frequency < 1 or save_every < 1:
            raise ValueError("Validation and checkpoint periods must be positive")
        for epoch in range(start_epoch, epochs):
            updates_at_start = applied_updates
            schedule_at_start = step
            if sampler:
                sampler.set_epoch(epoch)
            model.train()
            losses = []
            optimizer.zero_grad(set_to_none=True)
            for batch_index, views in enumerate(train_loader):
                if step >= total_steps:
                    break
                lr = cosine_value(step, schedule_steps, peak_lr, minimum_lr, warmup)
                decay = cosine_value(step, schedule_steps, wd_start, wd_end)
                for group in optimizer.param_groups:
                    group["lr"] = lr * group.get("lr_scale", 1.0)
                    group["weight_decay"] = decay * group.get("wd_multiplier", 1.0)
                batch = [move_batch(view, device) for view in views]
                group_start = (batch_index // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                update = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader)
                context = model.no_sync() if world > 1 and not is_fsdp(model) and not update else nullcontext()
                with context:
                    with torch.autocast(device_type=device.type, dtype=getattr(torch, amp_dtype), enabled=use_amp):
                        result = model(batch)
                    if not torch.isfinite(result["loss"]):
                        raise FloatingPointError("Non-finite loss")
                    scaler.scale(result["loss"] / divisor).backward()
                if update:
                    scaler.unscale_(optimizer)
                    if is_fsdp(model):
                        model.clip_grad_norm_(float(optim.get("clip_grad", 3.0)))
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(optim.get("clip_grad", 3.0)))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                losses.append(float(result["loss"].detach()))
            finished = epoch == epochs - 1 or step >= total_steps
            stopping = finished or epoch == args.stop_after_epoch
            val_loss, cls_std = validate(model, val_loader, device) if epoch % validation_frequency == 0 or stopping else (None, None)
            if val_loss is not None and not math.isfinite(val_loss):
                raise FloatingPointError("Non-finite validation alignment loss")
            if val_loss is not None:
                best = min(best, val_loss)
            should_save = (epoch + 1) % save_every == 0 or stopping
            model_state, optimizer_state = training_state(model, optimizer) if should_save else (None, None)
            if rank == 0:
                record = {
                    "epoch": epoch,
                    "global_step": step,
                    "optimizer_updates_this_epoch": applied_updates - updates_at_start,
                    "skipped_updates_this_epoch": (step - schedule_at_start) - (applied_updates - updates_at_start),
                    "train_loss": float(np.mean(losses)) if losses else None,
                    "validation_loss": val_loss,
                    "validation_cls_std": cls_std,
                    "best_validation_loss": best,
                }
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                checkpoint = {
                    "format_version": 3,
                    "selection_policy": "last",
                    "schedule_steps": schedule_steps,
                    "optimizer_contract": "rbf_training_v4",
                    "model_state_dict": model_state,
                    "optimizer_state_dict": optimizer_state,
                    "scaler_state_dict": scaler.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "global_step": step,
                    "planned_steps": total_steps,
                    "best_validation_loss": best,
                }
                if should_save:
                    torch.save(checkpoint, output / "last.pth")
                    torch.save(checkpoint, output / f"epoch_{epoch:04d}.pth")
                    if finished:
                        save_json(output / "selected_checkpoint.json", {
                            "policy": "last", "epoch": epoch, "file": f"epoch_{epoch:04d}.pth",
                        })
                print(json.dumps(record), flush=True)
            if stopping:
                break
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
