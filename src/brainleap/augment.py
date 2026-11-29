import numpy as np
import torch
from torch.nn import functional as F


def temporal_zscore(signal):
    """Normalize each ROI independently along the final (time) axis."""
    if signal.ndim < 2 or signal.shape[-1] < 2:
        raise ValueError("ROI time series require at least two frames")
    signal = signal.float()
    return (signal - signal.mean(dim=-1, keepdim=True)) / signal.std(
        dim=-1, keepdim=True, correction=1
    ).clamp_min(1e-6)


def _crop(sample, rng, roi_range, min_rois, time_range, time_out):
    signal, geometry = sample["signal"], sample["geometry"]
    roi_count = min(
        len(signal), max(min_rois, int(round(len(signal) * rng.uniform(*roi_range))))
    )
    rows = np.sort(rng.choice(len(signal), roi_count, replace=False))
    length = min(
        signal.shape[1], max(1, int(round(signal.shape[1] * rng.uniform(*time_range))))
    )
    start = int(rng.integers(0, signal.shape[1] - length + 1))
    crop = signal[rows, start : start + length]
    crop = F.interpolate(
        crop.unsqueeze(0), size=time_out, mode="linear", align_corners=False
    ).squeeze(0)
    return {"signal": crop, "geometry": geometry[rows]}


def _perturb(sample, config, rng, strength):
    signal = sample["signal"].clone()
    mask_factor, noise_factor, shift_max = (
        (0.8, 0.6, 1)
        if strength == 0
        else (1.0, 1.0, 2)
        if strength == 1
        else (1.2, 1.1, 2)
    )
    scale = float(config.get("scale_std", 0.02)) * noise_factor
    jitter = float(config.get("jitter_std_ratio", 0.01)) * noise_factor
    signal *= torch.from_numpy(
        rng.normal(1, scale, size=(len(signal), 1)).astype(np.float32)
    )
    noise = torch.from_numpy(rng.normal(size=signal.shape).astype(np.float32))
    signal += jitter * signal.std(dim=-1, keepdim=True).clamp_min(1e-6) * noise
    roi_mask = (
        rng.random(len(signal)) < float(config.get("roi_mask_prob", 0.05)) * mask_factor
    )
    signal[roi_mask] = 0
    if rng.random() < float(config.get("time_mask_prob", 0.05)) * mask_factor:
        lower, upper = config.get("time_mask_span_ratio", [0.05, 0.1])
        width = min(
            max(1, int(round(signal.shape[1] * rng.uniform(lower, upper)))),
            max(1, signal.shape[1] - 1),
        )
        start = int(rng.integers(0, signal.shape[1] - width + 1))
        signal[:, start : start + width] = 0
    signal = torch.roll(signal, int(rng.integers(-shift_max, shift_max + 1)), dims=-1)
    return {"signal": signal, "geometry": sample["geometry"]}


def make_views(sample, config, rng, deterministic=False):
    globals_ = [
        _crop(
            sample,
            rng,
            config.get("global_roi_ratio_range", [0.4, 0.7]),
            int(config.get("global_roi_min", 200)),
            config.get("global_crops_scale", [0.6, 1.0]),
            int(config.get("global_time", 200)),
        )
        for _ in range(2)
    ]
    locals_ = []
    n_local = int(config.get("local_crops_number", 6))
    for index in range(n_local):
        parent = globals_[0 if index < n_local // 2 else 1]
        locals_.append(
            _crop(
                parent,
                rng,
                config.get("local_roi_ratio_range", [0.2, 0.4]),
                int(config.get("local_roi_min", 50)),
                config.get("local_crops_scale", [0.3, 0.6]),
                int(config.get("local_time", 80)),
            )
        )
    views = globals_ + locals_
    if not deterministic:
        views = [
            _perturb(view, config, rng, min(index, 2))
            for index, view in enumerate(views)
        ]
    for view in views:
        view["signal"] = temporal_zscore(view["signal"])
    return views
