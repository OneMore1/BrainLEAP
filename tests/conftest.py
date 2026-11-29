import runpy
from pathlib import Path

import pytest
import torch

from brainleap.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


@pytest.fixture
def config():
    return load_config(ROOT / "configs/smoke.yaml")


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    namespace = runpy.run_path(str(ROOT / "scripts/make_synthetic_demo.py"))
    directory = tmp_path_factory.mktemp("synthetic")
    namespace["make_demo"](directory)
    return directory
