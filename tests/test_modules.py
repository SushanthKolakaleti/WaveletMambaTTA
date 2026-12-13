import math

import numpy as np
import pytest
import torch

from wmtta.modules.mamba import MambaBlock
from wmtta.modules.mamba_refiner import ResidualSubbandRefiner, LowRankResidualRefiner, count_parameters
from wmtta.modules.multidirectional_scan import multidirectional_scan
from wmtta.modules.selective_scan import parallel_linear_scan, sequential_scan
from wmtta.modules.vmf import mean_resultant_length, sample_vmf
from wmtta.modules.wavelet import dwt_haar, idwt_haar


def test_haar_exact_reconstruction_and_energy():
    x = torch.randn(1, 256, 64, 64, dtype=torch.float64)
    bands = dwt_haar(x)
    assert all(b.shape == (1, 256, 32, 32) for b in bands)
    assert torch.allclose(idwt_haar(bands), x, atol=1e-12)
    assert torch.allclose(sum(b.pow(2).sum() for b in bands), x.pow(2).sum())  # orthonormal


def test_haar_ll_is_scaled_block_average():
    x = torch.randn(2, 3, 4, 6)
    ll = dwt_haar(x)[0]
    avg = torch.nn.functional.avg_pool2d(x, 2)
    assert torch.allclose(ll, 2 * avg, atol=1e-6)


def test_haar_gradient_flows():
    x = torch.randn(1, 4, 8, 8, requires_grad=True)
    idwt_haar(dwt_haar(x)).sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_parallel_scan_matches_sequential():
    torch.manual_seed(0)
    a = torch.rand(3, 37, 5, 4)
    b = torch.randn(3, 37, 5, 4)
    assert torch.allclose(parallel_linear_scan(a, b), sequential_scan(a, b), atol=1e-5)


def test_mamba_parameter_count_and_causality():
    block = MambaBlock(32, d_state=16, d_conv=3, expand=2)
    assert count_parameters(block) == 9856
    u = torch.randn(1, 20, 32)
    v = u.clone()
    v[:, 10:] += 1.0  # change the future only
    assert torch.allclose(block(u)[:, :10], block(v)[:, :10], atol=1e-6)


def test_multidirectional_scan_restores_order():
    q = torch.randn(2, 5, 7, 3)
    assert torch.allclose(multidirectional_scan(q, lambda s: s, 4), q)
    assert torch.allclose(multidirectional_scan(q, lambda s: s, 1), q)


def test_mamba_refiner_parameter_count():
    refiner = ResidualSubbandRefiner(256, "mamba")
    assert count_parameters(refiner.in_proj) == 32800
    assert count_parameters(refiner.mixer) == 9856
    assert count_parameters(refiner.out_proj) == 33792
    assert count_parameters(refiner) == 76448  # deck: about 76 K


@pytest.mark.parametrize("mixer", ["mamba", "linear", "cnn"])
def test_zero_init_refiner_is_identity_and_trainable(mixer):
    refiner = ResidualSubbandRefiner(8, mixer, hidden_dim=4)
    bands = [torch.randn(1, 8, 6, 6) for _ in range(4)]
    out = refiner(bands)
    assert all(torch.equal(o, b) for o, b in zip(out, bands))
    sum(o.pow(2).sum() for o in out).backward()
    assert refiner.out_proj.weight.grad.abs().sum() > 0  # gradients reach phi


def test_lowrank_refiner_zero_init_and_mask():
    refiner = LowRankResidualRefiner(8, 36, rank=3, refine_subbands=("LH",))
    bands = [torch.randn(1, 8, 6, 6) for _ in range(4)]
    assert all(torch.equal(o, b) for o, b in zip(refiner(bands), bands))
    with torch.no_grad():
        refiner.B.normal_()
    out = refiner(bands)
    assert torch.equal(out[0], bands[0]) and not torch.equal(out[1], bands[1])


def test_vmf_samples_unit_norm_and_mean():
    mu = torch.nn.functional.normalize(torch.randn(2000, 256), dim=1)
    z = sample_vmf(mu, 1024.0, np.random.default_rng(0), torch.Generator().manual_seed(0))
    assert torch.allclose(z.norm(dim=1), torch.ones(2000), atol=1e-5)
    assert math.isclose((z * mu).sum(1).mean().item(), mean_resultant_length(256, 1024.0), abs_tol=5e-3)
