from copy import deepcopy

import torch
from torch import nn

from ..losses import SIGReg
from .backbone import VisionTransformer

PRESETS = {"tiny": (192, 12, 3), "small": (384, 12, 6), "base": (768, 12, 12)}


def build_encoder(config):
    model = deepcopy(config.get("model", config))
    preset = PRESETS.get(model.get("size", "base"), PRESETS["base"])
    norm = model.get("norm", {"type": "layernorm", "qk_type": "rmsnorm", "eps": 1e-6})
    encoder = VisionTransformer(
        img_size=tuple(model.get("img_size", [1000, 200])),
        patch_size=tuple(model.get("patch_size", [1, 40])),
        embed_dim=int(model.get("embed_dim", preset[0])),
        depth=int(model.get("depth", preset[1])),
        num_heads=int(model.get("num_heads", preset[2])),
        mlp_ratio=float(model.get("mlp_ratio", 4)),
        reg_tokens=int(model.get("reg_tokens", 4)),
        init_values=float(model.get("init_values", 1e-4)),
        norm_cfg=norm,
        drop_path_rate=float(model.get("drop_path_rate", 0.1)),
        geom_dim=int(model.get("geom_dim", 128)),
    )
    return encoder


class ProjectionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=2048, output_dim=512):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.model(features)


class BrainLEAP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = build_encoder(config)
        ssl = config.get("ssl", {})
        self.proj = nn.Sequential(
            ProjectionMLP(
                self.backbone.embed_dim,
                hidden_dim=int(ssl.get("hidden_dim", 2048)),
                output_dim=int(ssl.get("proj_dim", 512)),
            )
        )
        self.sigreg_loss = SIGReg(
            num_slices=int(ssl.get("num_slices", 4096)),
            n_points=int(ssl.get("n_points", 17)),
        )
        self.regularization_weight = float(ssl.get("regularization_weight", 0.05))
        self.n_global_views = int(ssl.get("n_global_views", 2))

    def forward(self, views, regularize=True, report_cls=False):
        if len(views) < self.n_global_views:
            raise ValueError("Missing global views")
        sizes = {len(view["signal"]) for view in views}
        if len(sizes) != 1:
            raise ValueError("Views must share batch size and sample order")
        features = torch.cat([self.backbone(view) for view in views], dim=0)
        projections = self.proj(features)
        z = projections.float().reshape(len(views), len(views[0]["signal"]), -1)
        centre = z[: self.n_global_views].mean(dim=0)
        per_sample = (z - centre.unsqueeze(0)).square().mean(dim=(0, 2))
        alignment = per_sample.mean()
        regularization = (
            self.sigreg_loss(z.flatten(0, 1)) if regularize else alignment.new_zeros(())
        )
        loss = (
            1 - self.regularization_weight
        ) * alignment + self.regularization_weight * regularization
        result = {
            "loss": loss,
            "alignment_loss": alignment,
            "weighted_inv_loss": (1 - self.regularization_weight) * alignment,
            "sigreg_loss": regularization,
            "alignment_per_sample": per_sample,
        }
        if report_cls:
            result["first_view_cls"] = features[: len(views[0]["signal"])].detach()
        return result
