"""Foreground entropy minimization (DAL-CRF Eq. 6, kept from CEB-MedSAM).

    L_EM = - sum_{p in C} P_p log P_p,   C = {p : P_p >= alpha},   P = sigmoid(mask logits)

Summed (not averaged) over the selected pixels of the low-resolution mask logits; lambda = 1e-4.
"""
import torch


def entropy_loss(logits, alpha, mode="fg"):
    """fg: P is the foreground probability (literal reading). conf: P is the probability of the predicted class."""
    prob = torch.sigmoid(logits)
    if mode == "conf":
        prob = torch.max(prob, 1.0 - prob)
    selected = prob >= alpha
    if not selected.any():
        return logits.sum() * 0.0
    p = prob[selected]
    return -(p * torch.log(p.clamp_min(1e-8))).sum()
