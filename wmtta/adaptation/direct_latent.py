"""Variable types without a refinement module.

FrozenEmbedding (E0):   Z~ = Z^0, nothing is optimized.
SpatialDirect (E1):     the embedding Z itself is the variable (CEB-MedSAM), initialized at Z^0.

Each parameterization returns (Z~, bands~): the refined spatial embedding before magnitude
preservation, and its subbands when they are available without an extra DWT (else None).
"""
import torch.nn as nn


class FrozenEmbedding(nn.Module):
    def __init__(self, z0):
        super().__init__()
        self.register_buffer("z0", z0)

    def forward(self):
        return self.z0, None


class SpatialDirect(nn.Module):
    def __init__(self, z0):
        super().__init__()
        self.z = nn.Parameter(z0.clone())

    def forward(self):
        return self.z, None
