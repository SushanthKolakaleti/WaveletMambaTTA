"""Residual subband refiners g_phi: the only trainable variables of the module-based arms.

    F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] in R^{4C}       joint subband representation
    Q_i = W_in F_i + b_in,  W_in in R^{d x 4C}              d = 32
    Y   = mixer(Q)                                           mixer = multidirectional Mamba (E9),
                                                             unidirectional Mamba (E8), linear (E5), 3x3 conv (E6)
    R_i^s = W_out^s Y_i + b_out^s                            one context, four corrections
    U~_i^s = U_i^s + R_i^s                                    W_out = 0, b_out = 0 at init, so U~ = U

Only subbands listed in `refine_subbands` receive their correction (Stage III, E10-E13).
"""
import torch
import torch.nn as nn

from .mamba import build_mamba
from .multidirectional_scan import multidirectional_scan
from .wavelet import SUBBANDS


class _MambaMixer(nn.Module):
    def __init__(self, d, d_state, d_conv, expand, num_directions, backend):
        super().__init__()
        self.mamba = build_mamba(d, d_state, d_conv, expand, backend)
        self.num_directions = num_directions

    def forward(self, q):  # [b, h, w, d]
        return multidirectional_scan(q, self.mamba, self.num_directions)


class _LinearMixer(nn.Module):
    """Position-wise linear map: input-dependent, no spatial context, no nonlinearity."""

    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)

    def forward(self, q):
        return self.linear(q)


class _ConvMixer(nn.Module):
    """One 3 x 3 convolution + GELU: local spatial context only (9,248 parameters for d = 32)."""

    def __init__(self, d, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(d, d, kernel, padding=kernel // 2)
        self.act = nn.GELU()

    def forward(self, q):
        return self.act(self.conv(q.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)


class ResidualSubbandRefiner(nn.Module):
    def __init__(self, channels, mixer="mamba", hidden_dim=32, d_state=16, d_conv=3, expand=2,
                 num_directions=4, refine_subbands=SUBBANDS, backend="torch"):
        super().__init__()
        self.in_proj = nn.Linear(4 * channels, hidden_dim)
        if mixer == "mamba":
            self.mixer = _MambaMixer(hidden_dim, d_state, d_conv, expand, num_directions, backend)
        elif mixer == "linear":
            self.mixer = _LinearMixer(hidden_dim)
        elif mixer == "cnn":
            self.mixer = _ConvMixer(hidden_dim)
        else:
            raise ValueError(f"unknown mixer {mixer}")
        self.out_proj = nn.Linear(hidden_dim, 4 * channels)
        nn.init.zeros_(self.out_proj.weight)  # zero-initialized residual
        nn.init.zeros_(self.out_proj.bias)
        mask = torch.tensor([float(s in refine_subbands) for s in SUBBANDS])
        self.register_buffer("subband_mask", mask)

    def forward(self, bands):
        """bands: list of 4 tensors [b, C, h, w] -> list of 4 corrected tensors."""
        features = torch.cat(bands, dim=1).permute(0, 2, 3, 1)  # [b, h, w, 4C]
        context = self.mixer(self.in_proj(features))  # [b, h, w, d]
        residual = self.out_proj(context).permute(0, 3, 1, 2)  # [b, 4C, h, w]
        corrections = residual.chunk(4, dim=1)
        return [band + m * c for band, c, m in zip(bands, corrections, self.subband_mask)]


class LowRankResidualRefiner(nn.Module):
    """Low-rank residual adapter (E7): R = reshape(A B^T), A in R^{M x r}, B in R^{4C x r}.

    The correction does not depend on the input; it is a rank-r free variable.
    B = 0 at init (LoRA convention), so U~ = U before adaptation.
    """

    def __init__(self, channels, positions, rank=37, refine_subbands=SUBBANDS):
        super().__init__()
        self.A = nn.Parameter(torch.randn(positions, rank) / rank**0.5)
        self.B = nn.Parameter(torch.zeros(4 * channels, rank))
        mask = torch.tensor([float(s in refine_subbands) for s in SUBBANDS])
        self.register_buffer("subband_mask", mask)

    def forward(self, bands):
        b, c, h, w = bands[0].shape
        residual = (self.A @ self.B.t()).t().reshape(1, 4 * c, h, w)
        corrections = residual.chunk(4, dim=1)
        return [band + m * r for band, r, m in zip(bands, corrections, self.subband_mask)]


def build_refiner(cfg, channels, positions):
    r = cfg["refiner"]
    subbands = tuple(cfg["refine_subbands"])
    if r["type"] == "lowrank":
        return LowRankResidualRefiner(channels, positions, r["rank"], subbands)
    directions = 4 if r.get("scan", "multi") == "multi" else 1
    return ResidualSubbandRefiner(channels, r["type"], r["hidden_dim"], r["d_state"], r["d_conv"], r["expand"],
                                  directions, subbands, r.get("backend", "torch"))


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
