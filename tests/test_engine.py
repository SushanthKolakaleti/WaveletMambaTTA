"""Engine checks with a tiny fake backbone (no MedSAM, CPU only)."""
import glob

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from wmtta.adaptation.engine import adapt, build_variable
from wmtta.backbones.base import FrozenBackbone
from wmtta.datasets.prompts import perturb_box
from wmtta.utils import CONFIGS, load_config

ARMS = sorted(glob.glob(str(CONFIGS / "arms" / "*.yaml")))


class FakeBackbone(FrozenBackbone):
    """Decoder = 1x1 conv of the embedding, plus a box-shaped bias. Frozen."""

    def __init__(self, channels=16):
        self.weight = torch.randn(1, channels, 1, 1, generator=torch.Generator().manual_seed(0)) * 0.5

    def decode_logits(self, z, box):
        logits = F.conv2d(z, self.weight)
        x0, y0, x1, y1 = [int(v) for v in box]
        bias = torch.full_like(logits, -2.0)
        bias[..., y0:y1 + 1, x0:x1 + 1] = 2.0
        return logits + bias


@pytest.mark.parametrize("path", ARMS)
def test_every_arm_starts_at_the_frozen_embedding(path):
    cfg = load_config(path)
    z0 = torch.randn(1, 16, 8, 8)
    z_tilde = build_variable(cfg, z0, init_seed=0)()[0]
    decoded = z0.norm(dim=1, keepdim=True) * F.normalize(z_tilde, dim=1)
    assert torch.allclose(decoded, z0, atol=1e-5)


@pytest.mark.parametrize("path", ARMS)
def test_every_arm_runs_and_only_the_variable_changes(path):
    cfg = load_config(path, {"stopping": {"adaptive": False, "t_max": 3}, "lambda_r": 1.0,
                             "refiner": {"hidden_dim": 4, "rank": 2}})
    backbone = FakeBackbone()
    z0, z_view = torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8)
    z0_copy, weight = z0.clone(), backbone.weight.clone()
    result = adapt(backbone, z0, z_view, [np.array([1, 1, 5, 5])], cfg, np.random.default_rng(0),
                   torch.Generator().manual_seed(0), 32, 32)
    assert result["prob"].shape == (32, 32)
    assert result["stop_step"] == (0 if cfg["variable"] == "none" else 3)
    assert torch.equal(z0, z0_copy) and torch.equal(backbone.weight, weight)


def test_displaced_prompt_keeps_size_when_inside():
    rng = np.random.default_rng(0)
    box = perturb_box((40, 40, 60, 80), "dp0.1", 200, 200, rng)
    assert box[2] - box[0] == 20 and box[3] - box[1] == 40
    assert box != (40, 40, 60, 80)
    assert perturb_box((40, 40, 60, 80), "lp0.1", 200, 200) == (38.0, 36.0, 62.0, 84.0)
