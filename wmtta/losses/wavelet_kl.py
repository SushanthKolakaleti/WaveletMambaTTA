"""Compression term: KL between the forward vMF e_i (moves with the variable) and the backward vMF b_i (fixed).

With fixed concentrations, up to a constant:
    KL[e_i || b_i] = kappa_b * A_C(kappa_e) * (1 - mu_e,i^T mu_b,i)

Spatial (CEB-MedSAM, Eq. 6):  L_KL     = kappa_b A_C(kappa_e) * mean_i (1 - mu_e,i^T mu_b,i),  i over H x W
Subband s:                     L_KL^s   = same, i over the M valid positions of subband s
Wavelet:                       L_WKL    = sum_s w_s beta_s L_KL^s
Reliability-weighted (E15):    L_RKL^s  = sum_i r_i^s l_i^s / (sum_i r_i^s + eps)
"""
from ..modules.vmf import mean_resultant_length


def kl_per_position(mu_e, mu_b, kappa_e, kappa_b):
    """mu_e, mu_b: [N, D] unit rows -> [N]."""
    scale = kappa_b * mean_resultant_length(mu_e.shape[1], kappa_e)
    return scale * (1.0 - (mu_e * mu_b).sum(1))


def vmf_kl(mu_e, mu_b, kappa_e, kappa_b, weights=None, eps=1e-8):
    if weights is None:
        # Same operation order as CEB-MedSAM kl_term, so E1 reproduces it exactly.
        scale = kappa_b * mean_resultant_length(mu_e.shape[1], kappa_e)
        return scale * (1.0 - (mu_e * mu_b).sum(1)).mean()
    per = kl_per_position(mu_e, mu_b, kappa_e, kappa_b)
    return (weights * per).sum() / (weights.sum() + eps)
