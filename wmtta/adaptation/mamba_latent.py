"""Module-based refinement (E5-E18): the parameters phi of a refiner g_phi are the variables.

    U~^s = U^s + R^s_phi(U),  Z~_phi = IDWT(U~)        U^s = DWT(Z^0)^s stays fixed

phi is created fresh for every test image (same seeded initialization) and discarded afterwards.
"""
import torch
import torch.nn as nn

from ..modules.mamba_refiner import build_refiner
from ..modules.wavelet import idwt_haar


class ModuleRefinement(nn.Module):
    def __init__(self, bands0, cfg, init_seed):
        super().__init__()
        for k, b in enumerate(bands0):
            self.register_buffer(f"u{k}", b.detach())
        _, channels, h, w = bands0[0].shape
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.refiner = build_refiner(cfg, channels, h * w)
        self.refiner.to(bands0[0].device)

    def forward(self):
        bands = self.refiner([self.u0, self.u1, self.u2, self.u3])
        return idwt_haar(bands), bands
