"""Selective state-space scan (Mamba S6) in plain PyTorch.

    h_t = exp(delta_t * A) h_{t-1} + delta_t * B_t * u_t
    y_t = C_t h_t + D * u_t

The recurrence h_t = a_t h_{t-1} + b_t is solved with a Hillis-Steele parallel scan: log2(L)
steps instead of L sequential steps. a_t = exp(delta_t * A) lies in (0, 1], so the scan is
numerically stable. `sequential_scan` is the slow reference used by the unit test.
"""
import torch


def parallel_linear_scan(a, b):
    """Inclusive scan of h_t = a_t * h_{t-1} + b_t (h_{-1} = 0) along dim 1."""
    length = a.shape[1]
    offset = 1
    while offset < length:
        b = torch.cat([b[:, :offset], a[:, offset:] * b[:, :-offset] + b[:, offset:]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a[:, :-offset]], dim=1)
        offset *= 2
    return b


def sequential_scan(a, b):
    h = torch.zeros_like(b[:, 0])
    out = []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, dim=1)


def selective_scan(u, delta, A, B, C, D, scan=parallel_linear_scan):
    """u, delta: [b, l, d]; A: [d, n]; B, C: [b, l, n]; D: [d]. Give y: [b, l, d]."""
    a = torch.exp(delta.unsqueeze(-1) * A)  # [b, l, d, n]
    bu = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)  # [b, l, d, n]
    h = scan(a, bu)
    return (h * C.unsqueeze(2)).sum(-1) + u * D
