from pathlib import Path

import torch

from .models import build_encoder
from .utils import sha256


def load_encoder(
    checkpoint, config, device="cpu", expected_sha256=None, trust_checkpoint=False
):
    checkpoint = Path(checkpoint)
    reference = config.get("checkpoint", {}).get("sha256")
    if reference and expected_sha256 and reference != expected_sha256:
        raise ValueError("Supplied SHA256 conflicts with the configured checkpoint")
    expected_sha256 = reference or expected_sha256
    actual = sha256(checkpoint)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("Checkpoint SHA256 does not match the supplied reference")
    raw = torch.load(checkpoint, map_location="cpu", weights_only=not trust_checkpoint)
    state = raw
    for key in ["model_state_dict", "state_dict", "model"]:
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ValueError("Checkpoint has no state dictionary")
    clean = {}
    for name, value in state.items():
        if not torch.is_tensor(value):
            continue
        for wrapper in [
            "module.",
            "_orig_mod.",
            "_fsdp_wrapped_module.",
            "_checkpoint_wrapped_module.",
        ]:
            name = name.replace(wrapper, "")
        if name in clean:
            raise ValueError(f"Duplicate checkpoint tensor: {name}")
        if torch.is_floating_point(value) and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
        clean[name] = value
    if any(name.startswith("backbone.") for name in clean):
        clean = {
            name[len("backbone.") :]: value
            for name, value in clean.items()
            if name.startswith("backbone.")
        }
    if not clean:
        raise ValueError("No encoder tensors found")
    encoder = build_encoder(config)
    encoder.load_state_dict(clean, strict=True)
    encoder.to(device).eval().requires_grad_(False)
    return encoder, {
        "checkpoint_sha256": actual,
        "encoder_tensors": len(clean),
        "qk_norm_profile": "rmsnorm",
    }
