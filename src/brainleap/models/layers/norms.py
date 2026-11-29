from functools import partial

from torch import nn


def build_norm_layer(norm_type="layernorm", eps=1e-6):
    if norm_type == "layernorm":
        return partial(nn.LayerNorm, eps=eps)
    if norm_type == "rmsnorm":
        return partial(nn.RMSNorm, eps=eps)
    raise ValueError(f"Unsupported norm type: {norm_type}")
