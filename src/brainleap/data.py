from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import make_views, temporal_zscore


def read_manifest(path):
    path = Path(path)
    table = pd.read_csv(
        path, dtype={"participant_id": str, "record_id": str, "atlas": str}
    )
    required = {"participant_id", "record_id", "split", "atlas", "signal", "geometry"}
    if not required.issubset(table.columns):
        raise ValueError(f"Manifest requires {sorted(required)}")
    if table[list(required)].isna().any().any():
        raise ValueError("Manifest has missing required values")
    if not set(table.split).issubset({"train", "val", "test"}):
        raise ValueError("Split must be train, val or test")
    if table.groupby("participant_id").split.nunique().max() > 1:
        raise ValueError("Participant overlaps training, validation or test")
    if table.groupby("record_id").participant_id.nunique().max() > 1:
        raise ValueError("record_id belongs to more than one participant")
    if table.duplicated(["record_id", "atlas"]).any():
        raise ValueError("Duplicate record/atlas row")
    for column in ["signal", "geometry"]:
        table[column] = table[column].map(
            lambda value: str(
                Path(value) if Path(value).is_absolute() else path.parent / value
            )
        )
    return table


def load_geometry(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            codes = archive["codes"].copy()
            ids = archive["label_ids"].copy() if "label_ids" in archive else None
    else:
        codes = np.load(path, allow_pickle=False)
        ids = None
    if codes.ndim != 2 or not np.isfinite(codes).all():
        raise ValueError("Expected finite ROI x GE matrix")
    return np.asarray(codes, dtype=np.float32), ids


def _read_window(row, window):
    geometry, label_ids = load_geometry(row["geometry"])
    path = Path(row["signal"])
    signal_ids = None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = (
                "signal" if "signal" in archive else "roi" if "roi" in archive else None
            )
            if key is None:
                raise ValueError("NPZ needs a signal or roi field")
            signal = archive[key].copy()
            signal_ids = archive["label_ids"].copy() if "label_ids" in archive else None
    else:
        signal = np.load(path, allow_pickle=False)
    if (
        signal_ids is not None
        and label_ids is not None
        and not np.array_equal(signal_ids, label_ids)
    ):
        raise ValueError("Signal and geometry ROI label orders differ")
    if signal.ndim != 2:
        raise ValueError("Signal must be a 2D ROI/time array")
    axes = row.get("signal_axes", "auto")
    if pd.isna(axes):
        axes = "auto"
    if axes == "time_roi":
        signal = signal.T
    elif axes == "auto":
        if signal.shape[0] == len(geometry) and signal.shape[1] == len(geometry):
            raise ValueError("Ambiguous square signal; specify signal_axes")
        if signal.shape[0] != len(geometry) and signal.shape[1] == len(geometry):
            signal = signal.T
    elif axes != "roi_time":
        raise ValueError("signal_axes must be roi_time, time_roi or auto")
    if signal.shape[0] != len(geometry):
        raise ValueError("Signal ROI count does not match geometry")
    start = row.get("start", 0)
    start = 0 if pd.isna(start) else int(start)
    if start < 0 or window < 2:
        raise ValueError("Window start must be nonnegative and length at least two frames")
    signal = signal[:, start : start + window].astype(np.float32)
    if signal.shape[1] != window or not np.isfinite(signal).all():
        raise ValueError("Insufficient or non-finite frames")
    return {"signal": torch.from_numpy(signal), "geometry": torch.from_numpy(geometry)}


def load_sample(row, window=200):
    sample = _read_window(row, window)
    sample["signal"] = temporal_zscore(sample["signal"])
    return sample


def _pretrain_minmax(signal):
    lower = signal.amin(dim=-1, keepdim=True)
    span = (signal.amax(dim=-1, keepdim=True) - lower).clamp_min(1e-6)
    return 2 * (signal - lower) / span - 1


class AtlasDataset(Dataset):
    def __init__(self, table, window=200):
        self.table = table.reset_index(drop=True)
        self.window = window

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        return load_sample(self.table.iloc[index], self.window)


class PretrainDataset(Dataset):
    def __init__(
        self,
        table,
        window=200,
        token_budget=800,
        augment=None,
        seed=42,
        deterministic=False,
    ):
        self.groups = [group for _, group in table.groupby("record_id", sort=False)]
        self.window, self.token_budget = window, token_budget
        self.augment = augment or {}
        self.seed, self.deterministic = seed, deterministic

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index]
        if "start" in group and group.start.fillna(0).nunique() > 1:
            raise ValueError("Atlas views within a record use different time starts")
        samples = [_read_window(row, self.window) for _, row in group.iterrows()]
        geometry_dims = {sample["geometry"].shape[1] for sample in samples}
        if len(geometry_dims) != 1:
            raise ValueError("Atlas geometry dimensions differ")
        signal = torch.cat([_pretrain_minmax(sample["signal"]) for sample in samples], dim=0)
        geometry = torch.cat([sample["geometry"] for sample in samples], dim=0)
        rng = np.random.default_rng(
            self.seed + index if self.deterministic else np.random.randint(2**31)
        )
        indices = rng.choice(
            len(signal), self.token_budget, replace=len(signal) < self.token_budget
        )
        indices.sort()
        sample = {"signal": signal[indices], "geometry": geometry[indices]}
        return make_views(sample, self.augment, rng, self.deterministic)


def collate_samples(samples, patch_time=40):
    if isinstance(samples[0], list):
        return [
            collate_samples([sample[index] for sample in samples], patch_time)
            for index in range(len(samples[0]))
        ]
    n_rois = max(len(sample["signal"]) for sample in samples)
    n_time = max(sample["signal"].shape[1] for sample in samples)
    n_time = ((n_time + patch_time - 1) // patch_time) * patch_time
    batch = {"signal": [], "geometry": [], "roi_valid_mask": []}
    for sample in samples:
        count, time = sample["signal"].shape
        signal = sample["signal"].new_zeros((n_rois, n_time))
        signal[:count, :time] = sample["signal"]
        geometry = sample["geometry"].new_zeros((n_rois, sample["geometry"].shape[1]))
        geometry[:count] = sample["geometry"]
        valid = torch.arange(n_rois) < count
        batch["signal"].append(signal)
        batch["geometry"].append(geometry)
        batch["roi_valid_mask"].append(valid)
    return {key: torch.stack(value) for key, value in batch.items()}
