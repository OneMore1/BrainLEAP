"""Distributed execution helpers for the RBF BrainLEAP training path."""

import math
from functools import partial

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset

from .data import collate_samples


class ValidationPartition(Dataset):
    """Equal forward counts across ranks; padded records receive zero weight."""

    def __init__(self, dataset, rank=0, world_size=1):
        if not len(dataset) or not 0 <= rank < world_size:
            raise ValueError("Nonempty validation data and valid rank are required")
        self.dataset, self.rank, self.world_size = dataset, rank, world_size

    def __len__(self):
        return math.ceil(len(self.dataset) / self.world_size)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = self.rank + index * self.world_size
        valid = position < len(self.dataset)
        return self.dataset[position if valid else 0], float(valid)


def collate_validation(items, patch_time=40):
    samples, weights = zip(*items)
    return collate_samples(list(samples), patch_time), torch.tensor(weights)


def is_fsdp(model):
    from torch.distributed.fsdp import FullyShardedDataParallel

    return isinstance(model, FullyShardedDataParallel)


def unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def activation_checkpoint_blocks(model):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )

    base = model.module if is_fsdp(model) else unwrap(model)
    block_type = type(base.backbone.blocks[0])
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ),
        check_fn=lambda module: isinstance(module, block_type),
    )


def wrap_model(model, strategy, world, device):
    if strategy not in ("ddp", "fsdp"):
        raise ValueError("distributed.strategy must be ddp or fsdp")
    if strategy == "fsdp":
        if device.type != "cuda" or world < 2:
            raise ValueError("FSDP requires CUDA and torchrun with at least two ranks")
        from torch.distributed.fsdp import FullyShardedDataParallel
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy

        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        return FullyShardedDataParallel(
            model,
            auto_wrap_policy=ModuleWrapPolicy({type(model.backbone.blocks[0])}),
            use_orig_params=True,
            sync_module_states=True,
            device_id=device,
        )
    if world > 1:
        if device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        return DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    return model


def training_state(model, optimizer):
    if not is_fsdp(model):
        return unwrap(model).state_dict(), optimizer.state_dict()
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        FullOptimStateDictConfig,
        FullStateDictConfig,
        StateDictType,
    )

    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        return model.state_dict(), FSDP.optim_state_dict(model, optimizer)


def restore_training_state(model, optimizer, state):
    if not is_fsdp(model):
        unwrap(model).load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        return
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        FullOptimStateDictConfig,
        FullStateDictConfig,
        StateDictType,
    )

    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
    ):
        model.load_state_dict(state["model_state_dict"], strict=True)
        local_state = FSDP.optim_state_dict_to_load(
            model, optimizer, state["optimizer_state_dict"]
        )
        optimizer.load_state_dict(local_state)
