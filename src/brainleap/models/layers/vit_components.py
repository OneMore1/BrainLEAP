from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
from timm.layers import DropPath, Mlp
from torch.nn import functional as F

from ...utils import _to_2tuple

class PatchEmbed(nn.Module):
    """Plain patch embedding for CxT inputs via Conv2d."""

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = (400, 40),
        patch_size: Union[int, Tuple[int, int]] = (20, 4),
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
        flatten: bool = True,
        bias: bool = True,
        strict_img_size: bool = True,
        dynamic_img_pad: bool = False,
    ) -> None:
        super().__init__()
        self.img_size = _to_2tuple(img_size)
        self.patch_size = _to_2tuple(patch_size)
        self.grid_size = (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1],
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten
        self.strict_img_size = strict_img_size
        self.dynamic_img_pad = dynamic_img_pad

        self.proj = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=bias,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (B, C, T), got {tuple(x.shape)}")

        _, c, t = x.shape
        if self.strict_img_size:
            if c != self.img_size[0] or t != self.img_size[1]:
                raise ValueError(
                    f"Input (C,T)=({c},{t}) does not match configured img_size={self.img_size}."
                )

        pad_c = (-c) % self.patch_size[0]
        pad_t = (-t) % self.patch_size[1]

        x = x.unsqueeze(1)  # (B, 1, C, T)
        if pad_c > 0 or pad_t > 0:
            if not self.dynamic_img_pad:
                raise ValueError(
                    f"Input (C,T)=({c},{t}) is not divisible by patch_size={self.patch_size}."
                )
            x = F.pad(x, (0, pad_t, 0, pad_c))

        x = self.proj(x)  # (B, D, C', T')
        grid_size = (x.shape[-2], x.shape[-1])
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        x = self.norm(x)
        return x, grid_size


class Attention(nn.Module):
    """Elementwise-gated attention over the dense ROI/time patch sequence."""

    def __init__(self, dim, num_heads, qk_norm):
        super().__init__()
        self.num_heads = num_heads
        if dim % num_heads:
            raise ValueError("Embedding dimension must be divisible by the number of heads")
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 4 * dim)
        self.q_norm = qk_norm(self.head_dim)
        self.k_norm = qk_norm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_padding_mask=None):
        b, n, dim = x.shape
        q, gate, k, v = self.qkv(x).split(dim, dim=-1)

        def heads(tensor):
            return tensor.reshape(b, n, self.num_heads, self.head_dim)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros_like(key_padding_mask, dtype=q.dtype)
            attn_mask.masked_fill_(key_padding_mask, float("-inf"))
            attn_mask = attn_mask.view(b, 1, 1, n)
        out = F.scaled_dot_product_attention(
            self.q_norm(heads(q).transpose(1, 2)),
            self.k_norm(heads(k).transpose(1, 2)),
            heads(v).transpose(1, 2), attn_mask=attn_mask
        )
        out = out.transpose(1, 2) * torch.sigmoid(heads(gate))
        return self.proj(out.reshape(b, n, dim))


class LayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_values: float = 1e-5,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_layer, qk_norm_layer, init_values, drop_path):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qk_norm_layer)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path else nn.Identity()

    def forward(self, x, key_padding_mask=None):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), key_padding_mask=key_padding_mask)))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
