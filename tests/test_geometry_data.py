import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from brainleap.data import PretrainDataset, collate_samples, load_sample, read_manifest, temporal_zscore
from brainleap.geometry import apply_transform, fps_anchors, load_transform, raw_codes
from brainleap.geometry import transform_id
from brainleap.extract import extract_features


def test_inference_zscore_uses_sample_sd(synthetic):
    row = read_manifest(synthetic / "manifest.csv").iloc[0]
    with np.load(row.signal) as source:
        raw = torch.from_numpy(source["signal"][:, :40].copy())
    actual = load_sample(row, 40)["signal"]
    expected = (raw - raw.mean(-1, keepdim=True)) / raw.std(-1, keepdim=True, correction=1).clamp_min(1e-6)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_temporal_zscore_flat_and_low_variance():
    signal = torch.tensor([[[3., 3., 3.], [0., 1e-8, 2e-8]]], dtype=torch.float64)
    result = temporal_zscore(signal)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, torch.tensor([[[0., 0., 0.], [-.01, 0., .01]]]))
    with pytest.raises(ValueError, match="at least two frames"):
        temporal_zscore(signal[..., :1])


def test_pretrain_scales_each_roi_over_full_window_before_cropping(synthetic, monkeypatch):
    table = read_manifest(synthetic / "manifest.csv")
    group = table[table.record_id == table.record_id.iloc[0]]
    raw = []
    for row in group.itertuples():
        with np.load(row.signal) as source:
            raw.append(source["signal"][:, :40])
    pool = np.concatenate(raw)
    expected = np.sort(np.random.default_rng(42).choice(len(pool), 8, replace=False))
    monkeypatch.setattr("brainleap.data.make_views", lambda sample, *_: sample)
    sample = PretrainDataset(group, window=40, token_budget=8, deterministic=True)[0]
    scaled = 2 * (pool - pool.min(axis=1, keepdims=True)) / np.maximum(
        np.ptp(pool, axis=1, keepdims=True), 1e-6
    ) - 1
    np.testing.assert_array_equal(sample["signal"].numpy(), scaled[expected])


def test_masked_pretraining_view_is_invariant_to_bold_offset(monkeypatch):
    table = pd.DataFrame({"record_id": ["r"]})
    ramp = torch.arange(40, dtype=torch.float32)
    raw = torch.stack([ramp, 2 * ramp])
    config = dict(global_time=40, global_crops_scale=[1, 1], local_crops_number=0,
                  scale_std=0, jitter_std_ratio=0, roi_mask_prob=0, time_mask_prob=1,
                  time_mask_span_ratio=[0.25, 0.25])
    monkeypatch.setattr(np.random, "randint", lambda *args: 123)

    def view(signal):
        monkeypatch.setattr("brainleap.data._read_window",
                            lambda *_: {"signal": signal, "geometry": torch.eye(2)})
        return PretrainDataset(table, window=40, token_budget=2, augment=config)[0][1]["signal"]

    output = view(raw + 10000)
    torch.testing.assert_close(output, view(raw), atol=0, rtol=0)
    # With a linear ramp of even length no unmasked frame is the midpoint.
    for row in output:
        values, counts = torch.unique(row, return_counts=True)
        assert counts.max() == 10 and len(values) == 31
        torch.testing.assert_close(row.std(), torch.tensor(1.))


def test_rbf_direct_formula_and_order(synthetic):
    transform = load_transform(synthetic / "geometry_transform.npz")
    raw, ids = raw_codes(
        synthetic / "atlas_a.nii.gz",
        transform["anchors"],
        transform["bandwidths"],
        chunk_size=7,
    )
    image = nib.load(synthetic / "atlas_a.nii.gz")
    labels = np.asarray(image.dataobj)
    xyz = nib.affines.apply_affine(image.affine, np.argwhere(labels == ids[0]))
    expected = np.concatenate(
        [
            np.exp(
                -((xyz[:, None] - transform["anchors"]) ** 2).sum(-1) / (2 * s * s)
            ).mean(0)
            for s in transform["bandwidths"]
        ]
    )
    np.testing.assert_allclose(raw[0], expected, rtol=2e-6, atol=1e-7)
    with np.load(synthetic / "atlas_a_ge.npz") as encoded:
        np.testing.assert_allclose(
            apply_transform(raw, transform), encoded["codes"], atol=1e-5
        )


def test_volume_weighted_composition(synthetic, tmp_path):
    image = nib.load(synthetic / "atlas_a.nii.gz")
    labels = np.asarray(image.dataobj).copy()
    transform = load_transform(synthetic / "geometry_transform.npz")
    raw, ids = raw_codes(synthetic / "atlas_a.nii.gz", transform["anchors"])
    counts = [int((labels == roi).sum()) for roi in ids[:2]]
    labels[labels == ids[1]] = ids[0]
    union = tmp_path / "union.nii.gz"
    nib.save(nib.Nifti1Image(labels, image.affine), union)
    merged, _ = raw_codes(union, transform["anchors"])
    np.testing.assert_allclose(
        merged[0], np.average(raw[:2], axis=0, weights=counts), rtol=1e-6, atol=1e-7
    )


def test_fps_deterministic():
    xyz = np.indices((4, 4, 4)).reshape(3, -1).T
    a, b = fps_anchors(xyz, 8), fps_anchors(xyz, 8)
    np.testing.assert_array_equal(a, b)
    assert len(np.unique(a, axis=0)) == 8


def test_transform_identity_uses_arrays_not_archive_serialization(synthetic, tmp_path):
    basis = load_transform(synthetic / "geometry_transform.npz")
    ident = transform_id(basis)
    np.savez(tmp_path / "other.npz", **{**basis, "metadata_json": "different container metadata"})
    assert transform_id(load_transform(tmp_path / "other.npz")) == ident
    basis["anchors"][0, 0] += 1
    assert transform_id(basis) != ident
    with np.load(synthetic / "atlas_a_ge.npz") as file:
        assert file["transform_id"].item() == ident


def test_inference_rejects_a_different_geometry_basis(synthetic, tmp_path):
    with pytest.raises(ValueError, match="paired RBF"):
        extract_features({"data": {"transform_id": "wrong basis"}},
                         synthetic / "manifest.csv", "unused.pth", tmp_path / "out")


def test_manifest_participant_overlap_rejected(synthetic, tmp_path):
    table = pd.read_csv(synthetic / "manifest.csv")
    table.loc[1, "split"] = "test"
    file = tmp_path / "overlap.csv"
    table.to_csv(file, index=False)
    with pytest.raises(ValueError, match="Participant overlaps"):
        read_manifest(file)


def test_label_order_rejected(synthetic, tmp_path):
    row = read_manifest(synthetic / "manifest.csv").iloc[0].copy()
    with np.load(row.signal) as archive:
        signal, ids = archive["signal"], archive["label_ids"]
    wrong = tmp_path / "wrong.npz"
    np.savez(wrong, signal=signal, label_ids=ids[::-1])
    row.signal = str(wrong)
    with pytest.raises(ValueError, match="label orders"):
        load_sample(row, window=40)


def test_pretrain_views_deterministic_and_paired(synthetic, config):
    table = read_manifest(synthetic / "manifest.csv")
    dataset = PretrainDataset(
        table[table.split == "train"],
        window=40,
        token_budget=16,
        augment=config["data"]["augment"],
        deterministic=True,
    )
    one, two = dataset[0], dataset[0]
    assert len(one) == 4 and len(dataset) == 20
    for a, b in zip(one, two):
        torch.testing.assert_close(a["signal"], b["signal"])
        torch.testing.assert_close(a["geometry"], b["geometry"])
        assert len(a["signal"]) == len(a["geometry"])
        torch.testing.assert_close(
            a["signal"].mean(-1), torch.zeros(len(a["signal"])), atol=1e-6, rtol=0
        )
    batch = collate_samples([one, two], patch_time=10)
    assert all(view["signal"].shape[0] == 2 for view in batch)


def test_negative_start_rejected(synthetic):
    row = read_manifest(synthetic / "manifest.csv").iloc[0].copy()
    row.start = -1
    with pytest.raises(ValueError, match="start"):
        load_sample(row, window=40)
