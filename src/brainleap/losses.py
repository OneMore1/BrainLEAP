"""Sliced characteristic-function regularization from the SIGReg equations."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class NormalityStatistic(nn.Module):
    def __init__(self, n_points=17, t_max=3.0):
        super().__init__()
        if n_points < 3 or n_points % 2 == 0:
            raise ValueError("n_points must be odd and >=3")
        grid = torch.linspace(0, t_max, n_points)
        target = torch.exp(-0.5 * grid.square())
        quadrature = torch.full_like(grid, 2 * t_max / (n_points - 1))
        quadrature[[0, -1]] *= 0.5
        self.register_buffer("t", grid)
        self.register_buffer("phi", target)
        self.register_buffer("weights", quadrature * target)

    def forward(self, projections):
        phase = projections.unsqueeze(-1) * self.t
        real = phase.cos().mean(dim=0)
        imaginary = phase.sin().mean(dim=0)
        world = 1
        if dist.is_available() and dist.is_initialized():
            from torch.distributed.nn.functional import all_reduce

            world = dist.get_world_size()
            real = all_reduce(real, op=dist.ReduceOp.SUM) / world
            imaginary = all_reduce(imaginary, op=dist.ReduceOp.SUM) / world
        error = (real - self.phi).square() + imaginary.square()
        return (error @ self.weights) * len(projections) * world


class SIGReg(nn.Module):
    def __init__(self, num_slices=4096, n_points=17):
        super().__init__()
        self.num_slices = num_slices
        self.univariate_test = NormalityStatistic(n_points)
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))

    def forward(self, features):
        features = features.float()
        step = self.global_step.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(step, op=dist.ReduceOp.MAX)
        generator = torch.Generator(device=features.device).manual_seed(int(step))
        directions = torch.randn(
            features.shape[-1],
            self.num_slices,
            device=features.device,
            generator=generator,
        )
        directions = F.normalize(directions, dim=0)
        self.global_step.add_(1)
        return self.univariate_test(features @ directions).mean()
