"""Reliability score of subband coefficients (a proposed heuristic, not a calibrated uncertainty).

    a_i^s = ||U_i^s||,  b_i^s = ||V_i^s||           from the frozen embeddings Z^0 and Z'
    r_i^s = 2 a b / (a^2 + b^2 + eps)               in [0, 1]; 1 when the magnitudes agree

Positions whose magnitude is below `min_ratio` x median magnitude of that subband (in either view)
have no reliable direction. They are excluded (valid = False) from the directional model, and r = 0.
No gradient flows through r.
"""
import torch


@torch.no_grad()
def subband_validity(u_flat, v_flat, min_ratio):
    """u_flat, v_flat: [M, C]. Give the valid mask [M]."""
    a, b = u_flat.norm(dim=1), v_flat.norm(dim=1)
    if min_ratio <= 0:
        return torch.ones_like(a, dtype=torch.bool)
    return (a >= min_ratio * a.median()) & (b >= min_ratio * b.median())


@torch.no_grad()
def subband_reliability(u_flat, v_flat, valid, eps=1e-8):
    a, b = u_flat.norm(dim=1), v_flat.norm(dim=1)
    r = 2 * a * b / (a.pow(2) + b.pow(2) + eps)
    return r * valid
