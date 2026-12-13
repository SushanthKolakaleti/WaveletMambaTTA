"""Dense contrastive refinement (DCR): InfoNCE over the positions of the augmented embedding.

    L_DCR^s = -1/M sum_i log [ exp(kappa_b z_i^T mu_b,i) / sum_j exp(kappa_b z_i^T mu_b,j) ],  z_i ~ vMF(mu_e,i, kappa_e)

Positive: the same position i of the same augmented subband. Negatives: every other position j of
that subband only (never other subbands). The spatial form (CEB-MedSAM) runs over the H x W positions.
Reliability-weighted (E16): L_RDCR^s = sum_i r_i^s l_i^s / (sum_i r_i^s + eps).
"""
import torch
import torch.nn.functional as F

from ..modules.vmf import sample_vmf


def dcr(mu_e, mu_b, kappa_e, kappa_b, rng, generator, weights=None, eps=1e-8):
    """mu_e, mu_b: [N, D] unit rows. One vMF sample per position per call."""
    z = sample_vmf(mu_e, kappa_e, rng, generator)
    logits = kappa_b * z @ mu_b.t()  # [N, N]; row i scores every candidate position j
    target = torch.arange(len(z), device=z.device)
    if weights is None:
        return F.cross_entropy(logits, target)
    per = F.cross_entropy(logits, target, reduction="none")
    return (weights * per).sum() / (weights.sum() + eps)
