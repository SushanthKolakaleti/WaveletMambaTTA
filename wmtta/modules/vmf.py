"""von Mises-Fisher (vMF) tools, copied unchanged from CEB-MedSAM (LatentCompression/latcomp/vmf.py).

    vMF(z; mu, kappa) = C_D(kappa) * exp(kappa * mu^T z),   z, mu unit vectors in R^D
    E[z] = A_D(kappa) * mu,   A_D(kappa) = I_{D/2}(kappa) / I_{D/2-1}(kappa)

Sampling follows Wood (1994): draw w = mu^T z by rejection, draw a uniform direction v orthogonal
to e1, and reflect e1 onto mu with a Householder map. kappa is fixed, so w has no gradient and the
sample is differentiable in mu (reparameterised sample).
"""
import math

import numpy as np
import torch
from scipy.special import ive


def mean_resultant_length(dim, kappa):
    """Give A_D(kappa) = I_{D/2}(kappa) / I_{D/2-1}(kappa), in (0, 1)."""
    return float(ive(dim / 2, kappa) / ive(dim / 2 - 1, kappa))


def sample_w(count, dim, kappa, rng):
    """Give `count` samples of w = mu^T z for vMF in R^dim (Wood 1994 rejection sampler)."""
    m = dim - 1
    b = m / (2 * kappa + math.sqrt(4 * kappa**2 + m**2))
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + m * math.log(1 - x0**2)
    out = np.empty(count)
    todo = np.arange(count)
    while len(todo):
        eps = rng.beta(m / 2, m / 2, size=len(todo))
        w = (1 - (1 + b) * eps) / (1 - (1 - b) * eps)
        accept = kappa * w + m * np.log(1 - x0 * w) - c >= np.log(rng.uniform(size=len(todo)))
        out[todo[accept]] = w[accept]
        todo = todo[~accept]
    return out


def sample_vmf(mu, kappa, rng, generator):
    """Give one sample z ~ vMF(mu_n, kappa) for each row n of mu (N x D, unit rows).

    rng: numpy Generator for w. generator: torch Generator on mu.device for v.
    """
    count, dim = mu.shape
    w = torch.as_tensor(sample_w(count, dim, kappa, rng), dtype=mu.dtype, device=mu.device)[:, None]
    v = torch.randn(count, dim - 1, device=mu.device, dtype=mu.dtype, generator=generator)
    v = v / v.norm(dim=1, keepdim=True)
    z0 = torch.cat([w, (1 - w.pow(2)).clamp_min(0).sqrt() * v], dim=1)  # sample around e1
    e1 = torch.zeros_like(mu)
    e1[:, 0] = 1.0
    u = e1 - mu  # Householder reflection that swaps e1 and mu
    scale = 2 * (u * z0).sum(1, keepdim=True) / u.pow(2).sum(1, keepdim=True).clamp_min(1e-12)
    return z0 - scale * u
