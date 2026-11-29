from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from brainleap.models import BrainLEAP


def two_steps(rank, uri, cfg):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        model = BrainLEAP(cfg)
        assert not any(p.requires_grad for p in model.backbone.global_geom_proj.parameters())
        assert "global_geom_proj.1.weight" in model.backbone.state_dict()
        wrapped = DistributedDataParallel(model, broadcast_buffers=False)
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.001)
        for _ in range(2):
            views = [{"signal": torch.randn(2, 4, 40), "geometry": torch.randn(2, 4, 4),
                      "roi_valid_mask": torch.ones(2, 4, dtype=torch.bool)} for _ in range(2)]
            optimizer.zero_grad(set_to_none=True)
            wrapped(views)["loss"].backward()
            assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
            optimizer.step()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_two_consecutive_updates(config, tmp_path):
    mp.spawn(two_steps, args=((tmp_path / "store").resolve().as_uri(), config),
             nprocs=2, join=True)
