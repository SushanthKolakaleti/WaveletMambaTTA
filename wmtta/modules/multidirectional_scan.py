"""Scan a 2-D grid as 1-D sequences, run one shared sequence model, restore and average (after VMamba).

    Y = 1/R * sum_r Restore_r(Mamba_phi(Scan_r(Q)))

Directions (R = 4): row-major forward, row-major reversed, column-major forward, column-major
reversed. R = 1 gives the unidirectional arm (row-major forward only).
"""
import torch

DIRECTIONS = ("row", "row_rev", "col", "col_rev")


def _scan(q, direction):
    b, h, w, d = q.shape
    if direction.startswith("row"):
        seq = q.reshape(b, h * w, d)
    else:
        seq = q.transpose(1, 2).reshape(b, h * w, d)
    return seq.flip(1) if direction.endswith("rev") else seq


def _restore(seq, direction, h, w):
    b, _, d = seq.shape
    if direction.endswith("rev"):
        seq = seq.flip(1)
    if direction.startswith("row"):
        return seq.reshape(b, h, w, d)
    return seq.reshape(b, w, h, d).transpose(1, 2)


def multidirectional_scan(q, model, num_directions=4):
    """q: [b, h, w, d] -> [b, h, w, d]. All directions run as one batch through the shared model."""
    b, h, w, _ = q.shape
    directions = DIRECTIONS[:num_directions]
    out = model(torch.cat([_scan(q, r) for r in directions], dim=0))
    parts = out.split(b, dim=0)
    return torch.stack([_restore(p, r, h, w) for p, r in zip(parts, directions)]).mean(0)
