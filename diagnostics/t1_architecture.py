"""T1: architecture compatibility of the refiner. No label-free loss is used.

Data: BKAI training images 0-49, prompt sp0.2, seed 0. Ground truth is used only as a diagnostic signal.

Part A (signal scale): mean per-position norm of Q = W_in F and of the mixer output Y at initialization.
Part B (gradient flow and output change): 10 Adam steps (lr 5e-3) with the supervised loss BCE + Dice.
    Record the gradient norm of each parameter group at steps 1, 2, 5, 10, the relative change of the embedding
    d_rel = mean_i ||Z^_i - Z0_i|| / ||Z0_i||, and Dice at step 10. `direct` (Z itself) is the reference.
Part C (localized correction, no decoder): fit the refiner output R = U~ - U to a target correction dU* by MSE,
    300 Adam steps, lr 5e-3. dU*_i = delta ||U_i|| v_i inside S (GT region on the 32 x 32 grid), 0 outside; delta = 0.3.
      shared: one random unit vector v for all positions in S (needs localization only).
      varied: a new random unit vector v_i for each position (needs a different correction per position).
    e_in = ||R_S - dU*_S|| / ||dU*_S||;  leak = mean_{i not in S} (||R_i|| / ||U_i||) / delta.

Usage: python t1_architecture.py <shard> <shards>
"""
import csv
import sys

import torch
import torch.nn.functional as F

from common import RESULTS, Variable, build, build_backbone, cases, grad_norms, keep_norm, mask_loss, mixer_output, scores, soft_prob
from wmtta.modules.wavelet import dwt_haar

NAMES = ("mamba_original", "mamba", "linear", "cnn")
DELTA, FIT_STEPS, LR, STEPS = 0.3, 300, 5e-3, 10


def part_a(name, bands):
    refiner = build(name, 0)
    with torch.no_grad():
        q, y = mixer_output(refiner, bands)
    return {"q_norm": float(q.norm(dim=-1).mean()), "y_norm": float(y.norm(dim=-1).mean())}


def part_b(backbone, case, name):
    z0 = case["z0"]
    variable = Variable(name, z0, 0)
    gt = torch.from_numpy(case["gt"]).to(z0.device).float()
    optimizer = torch.optim.Adam(variable.parameters(), lr=LR)
    out = {}
    for step in range(1, STEPS + 1):
        z, _ = variable()
        loss = mask_loss(soft_prob(backbone, keep_norm(z, z0), case["boxes"], case["h"], case["w"]), gt)
        optimizer.zero_grad()
        loss.backward()
        if step in (1, 2, 5, 10):
            out.update({f"{k}_s{step}": v for k, v in grad_norms(variable).items()})
        optimizer.step()
    with torch.no_grad():
        final = keep_norm(variable()[0], z0)
        prob = soft_prob(backbone, final, case["boxes"], case["h"], case["w"])
        out["d_rel"] = float(((final - z0).norm(dim=1) / z0.norm(dim=1).clamp_min(1e-8)).mean())
    out["dice_s10"] = scores(prob, case["gt"])["dice"]
    return out


def part_c(name, bands, region, kind, seed):
    u = torch.cat(bands, dim=1)  # [1, 4C, 32, 32]
    g = torch.Generator(device=u.device).manual_seed(seed)
    if kind == "shared":
        v = F.normalize(torch.randn(u.shape[1], 1, 1, generator=g, device=u.device), dim=0).expand(-1, *u.shape[2:])
    else:
        v = F.normalize(torch.randn(u.shape[1:], generator=g, device=u.device), dim=0)
    target = DELTA * u[0].norm(dim=0, keepdim=True) * v * region
    refiner = build(name, 0)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=LR)
    for _ in range(FIT_STEPS):
        r = torch.cat(refiner(bands), dim=1)[0] - u[0]
        loss = (r - target).pow(2).sum() / target.pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        r = torch.cat(refiner(bands), dim=1)[0] - u[0]
        inside = region[0].bool()
        e_in = float((r - target)[:, inside].norm() / target[:, inside].norm())
        rel = r.norm(dim=0) / u[0].norm(dim=0).clamp_min(1e-8)
        leak = float(rel[~inside].mean() / DELTA) if (~inside).any() else 0.0
    return {"e_in": e_in, "leak": leak}


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    rows = []
    for case in cases(backbone, "train", ("sp0.2",), [0], limit=50, shard=shard, shards=shards):
        bands = [b.detach() for b in dwt_haar(case["z0"])]
        gt = torch.from_numpy(case["gt"]).float()[None, None]
        region = (F.interpolate(gt, size=(32, 32), mode="area")[0] >= 0.5).float().to(case["z0"].device)
        base = {"image": case["image"], "region_size": int(region.sum())}
        for name in NAMES + ("direct",):
            row = {**base, "refiner": name, **part_b(backbone, case, name)}
            if name != "direct":
                row.update(part_a(name, bands))
                if region.sum() > 0:
                    for kind in ("shared", "varied"):
                        row.update({f"{k}_{kind}": v for k, v in part_c(name, bands, region, kind, 7).items()})
            rows.append(row)
        print(case["image"], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("image", "refiner", "region_size"), k))
    with open(RESULTS / f"t1_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
