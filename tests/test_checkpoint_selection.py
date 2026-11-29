import pytest
import torch

from brainleap import training
from brainleap.optimization import cosine_value


def test_schedule_keeps_the_original_horizon():
    import numpy as np

    steps, warm = 400 * 749, 1000
    lr, floor = .0025, 1e-6
    expected = np.r_[np.linspace(0., lr, warm),
                     floor + (lr - floor) * (1 + np.cos(np.arange(steps - warm)
                     * np.pi / (steps - warm))) / 2]
    for step in (0, 1, 999, 1000, 1001, 160 * 749 - 1, steps - 1):
        assert cosine_value(step, steps, lr, floor, warm) == pytest.approx(expected[step], abs=1e-16)


def test_validation_cls_dispersion_excludes_padding():
    class FixedCLS(torch.nn.Module):
        regularization_weight = 0.05

        def forward(self, views, **kwargs):
            return {"alignment_per_sample": torch.zeros(len(views[0]["signal"])),
                    "first_view_cls": views[0]["signal"]}

    loader = [([{"signal": torch.tensor([[1., 3.], [5., 3.], [99., 99.]])}],
               torch.tensor([1., 1., 0.]))]
    loss, std = training.validate(FixedCLS(), loader, torch.device("cpu"))
    assert loss == 0 and std == 1   # Population SD by coordinate: [2, 0].
