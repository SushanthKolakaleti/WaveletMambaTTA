"""Differentiable single-level orthonormal Haar DWT / IDWT, applied to every channel independently.

For each 2 x 2 block [[a, b], [c, d]] (rows, then columns):

    LL = (a + b + c + d) / 2      low along rows, low along columns
    LH = (a - b + c - d) / 2      low along rows, high along columns (responds to vertical edges)
    HL = (a + b - c - d) / 2      high along rows, low along columns (responds to horizontal edges)
    HH = (a - b - c + d) / 2      high along both (diagonal detail)

The first letter is the filter along the rows (height), the second along the columns (width).
The transform is orthonormal: IDWT(DWT(x)) = x and the energy is preserved.
"""
import torch

SUBBANDS = ("LL", "LH", "HL", "HH")


def dwt_haar(x):
    """[..., H, W] with even H, W -> list of 4 subbands [..., H/2, W/2] in the order of SUBBANDS."""
    if x.shape[-1] % 2 or x.shape[-2] % 2:
        raise ValueError(f"Haar DWT needs even spatial sizes, got {tuple(x.shape[-2:])}")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return [(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2]


def idwt_haar(bands):
    """Inverse of dwt_haar: list of 4 subbands [..., h, w] -> [..., 2h, 2w]."""
    ll, lh, hl, hh = bands
    a = (ll + lh + hl + hh) / 2
    b = (ll - lh + hl - hh) / 2
    c = (ll + lh - hl - hh) / 2
    d = (ll - lh - hl + hh) / 2
    top = torch.stack([a, b], dim=-1).flatten(-2)  # [..., h, 2w], columns interleaved
    bottom = torch.stack([c, d], dim=-1).flatten(-2)
    return torch.stack([top, bottom], dim=-2).flatten(-3, -2)  # [..., 2h, 2w], rows interleaved


def flat_positions(t):
    """[1, C, h, w] -> [h*w, C]: one row per position (row-major order)."""
    return t[0].reshape(t.shape[1], -1).t()
