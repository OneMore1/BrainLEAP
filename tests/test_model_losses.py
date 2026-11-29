import pytest
import torch
from conftest import ROOT

from brainleap.checkpoint import load_encoder
from brainleap.losses import NormalityStatistic, SIGReg
from brainleap.models import BrainLEAP, build_encoder
from brainleap.utils import load_config, sha256


def sample():
    return {
        "signal": torch.randn(2, 8, 40),
        "geometry": torch.randn(2, 8, 4),
        "roi_valid_mask": torch.ones(2, 8, dtype=torch.bool),
    }


def test_main_model_architecture_counts():
    model = BrainLEAP(load_config(ROOT / "configs/brainleap.yaml"))
    assert sum(p.numel() for p in model.backbone.parameters()) == 96240896
    assert sum(p.numel() for p in model.parameters()) == 103069440
    assert len(model.state_dict()) == 227
    assert tuple(model.backbone.pos_embed.shape) == (1, 5005, 768)


def test_joint_reordering_and_roi_features(config):
    torch.manual_seed(2)
    config["model"]["init_values"] = 0.1
    encoder = build_encoder(config).eval()
    data = sample()
    order = torch.randperm(8)
    reordered = {key: value[:, order] for key, value in data.items()}
    with torch.no_grad():
        result = encoder(data)
        torch.testing.assert_close(result, encoder(reordered), atol=2e-6, rtol=2e-5)
        mismatch = dict(data, geometry=data["geometry"][:, order])
        assert not torch.allclose(result, encoder(mismatch), atol=1e-6, rtol=1e-6)
        tokens, grid = encoder.forward_tokens(data, return_grid=True)
        assert tuple(grid) == (8, 4) and tokens.shape == (2, 32, 32)


def test_checkpoint_roundtrip_and_hash(config, tmp_path):
    model = BrainLEAP(config).eval()
    path = tmp_path / "model.pth"
    torch.save(
        {
            "model_state_dict": {
                "module." + key: value for key, value in model.state_dict().items()
            }
        },
        path,
    )
    loaded, receipt = load_encoder(path, config, expected_sha256=sha256(path))
    data = sample()
    with torch.no_grad():
        torch.testing.assert_close(model.backbone(data), loaded(data), atol=0, rtol=0)
    assert not any(p.requires_grad for p in loaded.parameters())
    assert receipt["checkpoint_sha256"] == sha256(path)
    with pytest.raises(ValueError, match="SHA256"):
        load_encoder(path, config, expected_sha256="0" * 64)
    torch.save({"state_dict": {"cls_token": model.backbone.cls_token.detach()}}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_encoder(path, config)


def test_configured_checksum_is_enforced_before_loading(config, tmp_path):
    path = tmp_path / "encoder.pth"
    torch.save(build_encoder(config).state_dict(), path)
    digest = sha256(path)
    config["checkpoint"] = {"sha256": digest}
    _, receipt = load_encoder(path, config)
    assert receipt["checkpoint_sha256"] == digest
    with pytest.raises(ValueError, match="conflicts"):
        load_encoder(path, config, expected_sha256="0" * 64)
    path.write_bytes(b"wrong download")
    with pytest.raises(ValueError, match="SHA256"):
        load_encoder(path, config)


def test_main_attention_uses_rmsnorm(config):
    encoder = build_encoder(config)
    attn = encoder.blocks[0].attn
    assert isinstance(attn.q_norm, torch.nn.RMSNorm) and isinstance(attn.k_norm, torch.nn.RMSNorm)
    assert isinstance(encoder.blocks[0].norm1, torch.nn.LayerNorm)
    assert "blocks.0.attn.q_norm.weight" in encoder.state_dict()
    config["model"]["norm"] = {"qk_type": "layernorm"}
    with pytest.raises(ValueError, match="RMSNorm for Q/K"):
        build_encoder(config)


def test_normality_equation_and_gradient():
    values = torch.randn(9, 5, requires_grad=True)
    statistic = NormalityStatistic()
    output = statistic(values)
    phase = values.unsqueeze(-1) * statistic.t
    expected = (
        ((phase.cos().mean(0) - statistic.phi) ** 2 + phase.sin().mean(0) ** 2)
        @ statistic.weights
        * 9
    )
    torch.testing.assert_close(output, expected)
    output.mean().backward()
    assert torch.isfinite(values.grad).all()
    reg = SIGReg(num_slices=8)
    assert torch.isfinite(reg(values.detach()))
    assert int(reg.global_step) == 1


def test_pretraining_backprop(config):
    model = BrainLEAP(config).train()
    result = model([sample() for _ in range(4)])
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert model.backbone.patch_embed.proj.weight.grad is not None
    assert torch.isfinite(model.backbone.patch_embed.proj.weight.grad).all()
