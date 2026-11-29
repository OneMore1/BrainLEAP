import math
import re


def cosine_value(step, horizon, initial, final, warmup=0):
    if step >= horizon:
        return final
    if step < warmup:
        return initial * step / max(1, warmup - 1)
    progress = (step - warmup) / (horizon - warmup)
    return final + (initial - final) * (1 + math.cos(math.pi * progress)) / 2


def get_params_groups_with_decay(model, weight_decay=0.05, layer_decay=1.0):
    if not 0 < layer_decay <= 1:
        raise ValueError("layer_decay must be in (0, 1]")
    base = getattr(model, "module", model)
    last = len(base.backbone.blocks) + 1
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        name = name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        layer = last
        if name.startswith("backbone."):
            local = name.removeprefix("backbone.")
            if local.startswith(("pos_embed", "patch_embed.", "cls_token")):
                layer = 0
            elif match := re.match(r"blocks\.(\d+)\.", local):
                layer = int(match.group(1)) + 1
        scale = layer_decay ** (last - layer)
        no_decay = name.endswith(".bias") or any(
            key in name.lower() for key in ("norm", ".bn", ".ln", ".gn", "gamma", "layer_scale", "pos_embed", "cls_token")
        )
        group = groups.setdefault((scale, no_decay), {
            "params": [], "weight_decay": 0.0 if no_decay else weight_decay,
            "wd_multiplier": 0.0 if no_decay else 1.0, "lr_scale": scale,
        })
        group["params"].append(parameter)
    return list(groups.values())
