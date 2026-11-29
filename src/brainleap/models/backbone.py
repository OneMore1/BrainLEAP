"""RBF-conditioned transformer for ROI-by-time windows."""

import torch
from torch import nn
from torch.nn import functional as F
from timm.layers import trunc_normal_
from timm.models.vision_transformer import get_init_weights_vit, named_apply

from .layers.norms import build_norm_layer
from .layers.vit_components import Block, PatchEmbed


class VisionTransformer(nn.Module):
    def __init__(self, *, img_size, patch_size, embed_dim, depth, num_heads,
                 mlp_ratio, reg_tokens, init_values, norm_cfg, drop_path_rate, geom_dim):
        super().__init__()
        if patch_size[0] != 1:
            raise ValueError("The RBF encoder uses one ROI per spatial patch")
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + reg_tokens
        self.patch_embed = PatchEmbed(img_size, patch_size, embed_dim,
                                      strict_img_size=False, dynamic_img_pad=True)
        self.base_grid_size = self.patch_embed.grid_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, reg_tokens, embed_dim)) if reg_tokens else None
        self.pos_embed = nn.Parameter(torch.randn(
            1, self.patch_embed.num_patches + self.num_prefix_tokens, embed_dim
        ) * 0.02)
        self.patch_geom_proj = nn.Sequential(nn.LayerNorm(geom_dim), nn.Linear(geom_dim, embed_dim))
        # Present in the released weights; prefix tokens do not consume geometry.
        self.global_geom_proj = nn.Sequential(nn.LayerNorm(geom_dim), nn.Linear(geom_dim, embed_dim))
        self.global_geom_proj.requires_grad_(False)
        eps = float(norm_cfg.get("eps", 1e-6))
        if norm_cfg.get("type", "layernorm") != "layernorm" or norm_cfg.get("qk_type", "rmsnorm") != "rmsnorm":
            raise ValueError("The RBF encoder uses LayerNorm in its blocks and RMSNorm for Q/K")
        norm = build_norm_layer("layernorm", eps)
        qk_norm = build_norm_layer("rmsnorm", eps)
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  norm_layer=norm, qk_norm_layer=qk_norm, init_values=init_values,
                  drop_path=p)
            for p in torch.linspace(0, drop_path_rate, depth).tolist()
        ])
        self.norm = norm(embed_dim)
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        if self.reg_token is not None:
            nn.init.normal_(self.reg_token, std=1e-6)
        named_apply(get_init_weights_vit("", 0.), self)

    def _time_position(self, grid):
        # Interpolate the learned patch grid before sharing positions across ROIs.
        pos = self.pos_embed[:, self.num_prefix_tokens:].reshape(1, *self.base_grid_size, self.embed_dim)
        if tuple(grid) != tuple(self.base_grid_size):
            pos = F.interpolate(pos.permute(0, 3, 1, 2), size=grid, mode="bicubic",
                                align_corners=False).permute(0, 2, 3, 1)
        pos = pos.mean(dim=1, keepdim=True).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(1, grid[1]), mode="bilinear", align_corners=False)
        return pos.permute(0, 2, 3, 1).expand(-1, grid[0], -1, -1).reshape(1, -1, self.embed_dim)

    def _tokens(self, sample):
        signal = sample["signal"].to(dtype=self.pos_embed.dtype)
        geom = sample["geometry"].to(signal)
        if geom.ndim != 3 or geom.shape[:2] != signal.shape[:2]:
            raise ValueError("Signal and geometry must have matching batch and ROI dimensions")
        patch, grid = self.patch_embed(signal)
        patch = patch + self._time_position(grid)
        valid = sample.get("roi_valid_mask")
        geom = torch.nan_to_num(geom, nan=0., posinf=0., neginf=0.)
        padding = None
        if valid is not None:
            if valid.shape != signal.shape[:2]:
                raise ValueError("ROI validity mask must match the batch and ROI dimensions")
            valid = valid.to(device=signal.device, dtype=torch.bool)
            geom = geom * valid.unsqueeze(-1)
            prefix_valid = valid.new_ones((len(valid), self.num_prefix_tokens))
            padding = ~torch.cat([prefix_valid, valid.repeat_interleave(grid[1], dim=1)], dim=1)
        geom = geom.unsqueeze(2).expand(-1, -1, grid[1], -1).reshape(len(signal), -1, geom.shape[-1])
        patch = patch + self.patch_geom_proj(geom.to(patch))
        prefix = self.cls_token if self.reg_token is None else torch.cat([self.cls_token, self.reg_token], dim=1)
        prefix = prefix.expand(len(signal), -1, -1) + self.pos_embed[:, :self.num_prefix_tokens]
        tokens = torch.cat([prefix, patch], dim=1)
        for block in self.blocks:
            tokens = block(tokens, key_padding_mask=padding)
        return self.norm(tokens), grid

    def forward_tokens(self, sample, return_grid=False):
        tokens, grid = self._tokens(sample)
        patch = tokens[:, self.num_prefix_tokens:]
        return (patch, grid) if return_grid else patch

    def forward(self, sample, return_tokens=False):
        tokens, _ = self._tokens(sample)
        return tokens[:, self.num_prefix_tokens:] if return_tokens else tokens[:, 0]
