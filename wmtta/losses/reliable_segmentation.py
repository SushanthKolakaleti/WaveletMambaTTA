"""Cross-view reliable segmentation loss (E17, E18). Replaces L_EM.

    P^0 = D(Z^0, E_p(b)),  P' = D(Z', E_p(b))                 two frozen predictions
    u_p = |P^0_p - P'_p|,  r_p = 1 - u_p
    C_F = {p : min(P^0_p, P'_p) >= alpha},  C_B = {p : max(P^0_p, P'_p) <= 1 - alpha}
    L_RSEG = - sum_{C_F} r_p log P_phi,p / (sum_{C_F} r_p + eps)
             - sum_{C_B} r_p log(1 - P_phi,p) / (sum_{C_B} r_p + eps)

r, C_F and C_B are computed once (no gradient) and stay fixed during the optimization.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def reliable_sets(logits_0, logits_view, alpha):
    p0, pv = torch.sigmoid(logits_0), torch.sigmoid(logits_view)
    weight = 1.0 - (p0 - pv).abs()
    foreground = torch.minimum(p0, pv) >= alpha
    background = torch.maximum(p0, pv) <= 1.0 - alpha
    return foreground, background, weight


def rseg_loss(logits, foreground, background, weight, eps=1e-8):
    log_p = F.logsigmoid(logits)  # log P
    log_not_p = F.logsigmoid(-logits)  # log (1 - P)
    loss = logits.sum() * 0.0
    if foreground.any():
        w = weight[foreground]
        loss = loss - (w * log_p[foreground]).sum() / (w.sum() + eps)
    if background.any():
        w = weight[background]
        loss = loss - (w * log_not_p[background]).sum() / (w.sum() + eps)
    return loss
