import numpy as np
import torch
import torch.nn.functional as F

from wmtta.losses.reliability import subband_reliability, subband_validity
from wmtta.losses.reliable_segmentation import reliable_sets, rseg_loss
from wmtta.losses.wavelet_contrastive import dcr
from wmtta.losses.wavelet_kl import kl_per_position, vmf_kl
from wmtta.modules.vmf import mean_resultant_length


def unit(n, d, seed=0):
    return F.normalize(torch.randn(n, d, generator=torch.Generator().manual_seed(seed)), dim=1)


def test_kl_matches_conference_formula_and_is_zero_when_aligned():
    mu_e, mu_b = unit(50, 16, 0), unit(50, 16, 1)
    expected = 10.0 * mean_resultant_length(16, 1024.0) * (1 - (mu_e * mu_b).sum(1)).mean()
    assert torch.allclose(vmf_kl(mu_e, mu_b, 1024.0, 10.0), expected)
    assert vmf_kl(mu_b, mu_b, 1024.0, 10.0).abs() < 1e-6


def test_weighted_kl_with_uniform_weights_equals_mean():
    mu_e, mu_b = unit(50, 16, 0), unit(50, 16, 1)
    weighted = vmf_kl(mu_e, mu_b, 1024.0, 10.0, weights=torch.ones(50), eps=0.0)
    assert torch.allclose(weighted, kl_per_position(mu_e, mu_b, 1024.0, 10.0).mean())


def test_dcr_lower_for_matching_positions():
    mu_b = unit(64, 32, 1)
    gen = lambda: (np.random.default_rng(0), torch.Generator().manual_seed(0))  # noqa: E731
    aligned = dcr(mu_b.clone(), mu_b, 1024.0, 10.0, *gen())
    shuffled = dcr(mu_b[torch.randperm(64)], mu_b, 1024.0, 10.0, *gen())
    assert aligned < shuffled


def test_reliability_range_and_exclusion():
    u = torch.randn(100, 8)
    r = subband_reliability(u, u, torch.ones(100, dtype=torch.bool))
    assert torch.allclose(r, torch.ones(100), atol=1e-6)
    v = u * 4.0
    r = subband_reliability(u, v, torch.ones(100, dtype=torch.bool))
    assert torch.allclose(r, torch.full((100,), 8 / 17), atol=1e-5)  # 2*4/(1+16)
    u[0] = 0.0
    valid = subband_validity(u, v, 1e-3)
    assert not valid[0] and valid[1:].all()


def test_reliable_sets_and_loss():
    l0 = torch.tensor([[[[5.0, -5.0, 5.0, 0.0]]]])
    lv = torch.tensor([[[[5.0, -5.0, -5.0, 0.0]]]])
    fg, bg, w = reliable_sets(l0, lv, 0.95)
    assert fg.flatten().tolist() == [True, False, False, False]
    assert bg.flatten().tolist() == [False, True, False, False]
    good = rseg_loss(torch.tensor([[[[9.0, -9.0, 0.0, 0.0]]]]), fg, bg, w)
    bad = rseg_loss(torch.tensor([[[[-9.0, 9.0, 0.0, 0.0]]]]), fg, bg, w)
    assert good < bad
