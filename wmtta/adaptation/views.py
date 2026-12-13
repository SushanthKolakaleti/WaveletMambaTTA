"""Augmented view x' = A(x) = clip(g * x^q, 0, 1); intensities change, every pixel stays in place.

g ~ U[0.8, 1.2], q = 1.25^u, u ~ U[-1, 1]. Same draws as CEB-MedSAM ("mild" view, CPU generator).
"""
import numpy as np
import torch


def _uniform(generator, low, high):
    return low + (high - low) * torch.rand((1,), generator=generator)


def augmented_view(x, generator):
    gain = _uniform(generator, 0.8, 1.2).item()
    gamma = float(torch.exp(_uniform(generator, -1.0, 1.0) * np.log(1.25)))
    return (gain * x.clamp_min(1e-6).pow(gamma)).clamp(0.0, 1.0)
