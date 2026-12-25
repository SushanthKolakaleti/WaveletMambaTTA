"""T3: do the label-free loss terms point toward the correction the decoder needs?

Data: BKAI training images 0-49, 5 prompts, seed 0 (250 cases, the T2 cases).
All gradients are taken at Z = Z0 with respect to Z (the variable of E1 and E4). The second view is the seed-0 view.

Terms (alignment terms use Z directly; decoder terms use the magnitude-preserved Z^):
    kl_s, dcr_s     spatial KL and DCR (E1)            kl_w, dcr_w   wavelet KL and DCR (E4), w_s = 1/4
    em              foreground entropy (lambda 1e-4 in the objectives)
    rseg            reliable segmentation loss (E17/E18, lambda_R 3)
    E1   = kl_s + dcr_s + 1e-4 em          E4 = kl_w + dcr_w + 1e-4 em
    E18  = reliability-weighted kl_w + dcr_w + 3 rseg
References:
    gt       BCE + Dice on the ground truth
    oracle   o = Z* - Z0, with Z* the T2 oracle_kn embedding of the same case (outputs/t2_oracle/)
Per term (g = gradient; descent moves along -g):
    norm      ||g|| (weighted as in the objective for E1/E4/E18 components)
    cos_o     cos(-g, o)            cos_gt   cos(g, g_gt)
    first-order step: Z_s = Z0 - eta g, eta = 0.02 ||Z0|| / ||g|| (a 2% step), decode Z^_s, dP = P(Z_s) - P0;
    dP_fn = mean dP over missed pixels (G and not M0); dP_fp = mean dP over extra pixels (M0 and not G);
    dP_tp = mean dP over correct foreground (G and M0). Recovery wants dP_fn > 0, dP_fp < 0, dP_tp >= 0.
Pairwise conflicts: cos(g_a, g_b) for (kl_s, dcr_s), (kl_s, em), (dcr_s, em), (kl_w, dcr_w), (dcr_w, rseg).

Usage: python t3_loss_directions.py <shard> <shards>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import CFG, PROMPTS, RESULTS, build_backbone, cases, keep_norm, mask_loss, soft_prob
from wmtta.adaptation.engine import _wavelet_reference
from wmtta.losses.foreground_entropy import entropy_loss
from wmtta.losses.reliable_segmentation import reliable_sets, rseg_loss
from wmtta.losses.wavelet_contrastive import dcr
from wmtta.losses.wavelet_kl import vmf_kl
from wmtta.modules.wavelet import SUBBANDS, dwt_haar, flat_positions
from wmtta.utils import stable_seed

ORACLE = Path(__file__).resolve().parent.parent / "outputs" / "t2_oracle"
KE, KB, ALPHA, STEP = CFG["kappa_e"], CFG["kappa_b"], CFG["alpha"], 0.02
PAIRS = [("kl_s", "dcr_s"), ("kl_s", "em"), ("dcr_s", "em"), ("kl_w", "dcr_w"), ("dcr_w", "rseg")]


def term_functions(backbone, case):
    z0, zv, boxes = case["z0"], case["views"][0], case["boxes"]
    key = stable_seed(0, case["image"], "mild", "CBES", case["structure"], case["prompt"])
    mu_b = F.normalize(flat_positions(zv), dim=1)
    ref = _wavelet_reference(CFG, z0, zv)
    with torch.no_grad():
        sets = [reliable_sets(backbone.decode_logits(z0, b), backbone.decode_logits(zv, b), ALPHA) for b in boxes]
    gt = torch.from_numpy(case["gt"]).to(z0.device).float()

    def noise():
        return np.random.default_rng(key), torch.Generator(device=z0.device).manual_seed(key)

    def kl_s(z):
        return vmf_kl(F.normalize(flat_positions(z), dim=1), mu_b, KE, KB)

    def dcr_s(z):
        return dcr(F.normalize(flat_positions(z), dim=1), mu_b, KE, KB, *noise())

    def wavelet(z, kind, weighted=False):
        total, (rng, gen) = 0.0, noise()
        for k, s in enumerate(SUBBANDS):
            r = ref[s]
            mu = F.normalize(flat_positions(dwt_haar(z)[k]), dim=1)[r["valid"]]
            w = r["r"] if weighted else None
            total = total + 0.25 * (vmf_kl(mu, r["mu_b"], KE, KB, w) if kind == "kl" else dcr(mu, r["mu_b"], KE, KB, rng, gen, w))
        return total

    def em(z):
        d = keep_norm(z, z0)
        return sum(entropy_loss(backbone.decode_logits(d, b), ALPHA, CFG["em_mode"]) for b in boxes)

    def rseg(z):
        d = keep_norm(z, z0)
        return sum(rseg_loss(backbone.decode_logits(d, b), *s) for b, s in zip(boxes, sets))

    def gt_term(z):
        return mask_loss(soft_prob(backbone, keep_norm(z, z0), boxes, case["h"], case["w"]), gt)

    return {
        "kl_s": kl_s, "dcr_s": dcr_s, "kl_w": lambda z: wavelet(z, "kl"), "dcr_w": lambda z: wavelet(z, "dcr"),
        "em": em, "rseg": rseg,
        "E1": lambda z: kl_s(z) + dcr_s(z) + 1e-4 * em(z),
        "E4": lambda z: wavelet(z, "kl") + wavelet(z, "dcr") + 1e-4 * em(z),
        "E18": lambda z: wavelet(z, "kl", True) + wavelet(z, "dcr", True) + 3.0 * rseg(z),
        "gt": gt_term,
    }


def gradient(fn, z0):
    z = z0.clone().requires_grad_(True)
    return torch.autograd.grad(fn(z), z)[0]


def step_effect(backbone, case, direction, p0, groups):
    z0 = case["z0"]
    eta = STEP * z0.norm() / direction.norm().clamp_min(1e-12)
    with torch.no_grad():
        p = soft_prob(backbone, keep_norm(z0 - eta * direction, z0), case["boxes"], case["h"], case["w"]).cpu().numpy()
    dp = p - p0
    return {k: float(dp[m].mean()) if m.any() else np.nan for k, m in groups.items()}


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    rows = []
    for case in cases(backbone, "train", PROMPTS, [0], limit=50, shard=shard, shards=shards):
        z0 = case["z0"]
        oracle = torch.load(ORACLE / f"{case['image']}_{case['prompt']}.pt").to(z0.device).float() - z0
        with torch.no_grad():
            p0 = soft_prob(backbone, z0, case["boxes"], case["h"], case["w"]).cpu().numpy()
        m0, gt = p0 > 0.5, case["gt"]
        groups = {"dP_fn": gt & ~m0, "dP_fp": m0 & ~gt, "dP_tp": gt & m0}
        grads = {k: gradient(fn, z0) for k, fn in term_functions(backbone, case).items()}
        grads["oracle"] = -oracle  # so that descent (-g) moves toward Z*
        base = {"image": case["image"], "prompt": case["prompt"], "fn_px": int(groups["dP_fn"].sum()), "fp_px": int(groups["dP_fp"].sum())}
        for name, g in grads.items():
            g_flat = g.flatten()
            row = {**base, "term": name, "norm": float(g_flat.norm()),
                   "cos_o": float(F.cosine_similarity(-g_flat, oracle.flatten(), dim=0)),
                   "cos_gt": float(F.cosine_similarity(g_flat, grads["gt"].flatten(), dim=0))}
            row.update(step_effect(backbone, case, g, p0, groups))
            rows.append(row)
        for a, b in PAIRS:
            rows.append({**base, "term": f"{a}|{b}", "cos_pair": float(F.cosine_similarity(grads[a].flatten(), grads[b].flatten(), dim=0))})
        print(case["image"], case["prompt"], flush=True)
    keys = ["image", "prompt", "term", "fn_px", "fp_px", "norm", "cos_o", "cos_gt", "dP_fn", "dP_fp", "dP_tp", "cos_pair"]
    with open(RESULTS / f"t3_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys, restval="")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
