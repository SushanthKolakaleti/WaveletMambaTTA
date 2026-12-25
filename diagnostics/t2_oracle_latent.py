"""T2: oracle latent optimization. Can the frozen MedSAM decoder produce the correct mask from some embedding?

Data: BKAI training images 0-49, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seed 0 (250 cases).
Variable: Z itself (1,048,576 values). Loss: BCE + Dice on the ground truth (diagnostic only). Adam, 100 fixed steps.
Arms:
    oracle_kn   Z^ = ||Z0_i|| Z_i / ||Z_i|| (magnitude preservation, as in the method), lr 5e-3
    oracle_free Z^ = Z (no magnitude preservation), lr 5e-3
Records at steps 0 (frozen), 3, 10, 25, 50, 100:
    Dice; FN% = 100 |G \\ M| / |G|; FP% = 100 |M \\ G| / |G|;
    FN_out% = 100 |(G \\ M) outside the box| / |G| (missed pixels outside the given box);
    G_out% = 100 |G outside the box| / |G| (share of the polyp outside the box; same for all steps);
    d_rel = mean_i ||Z^_i - Z0_i|| / ||Z0_i||.
At step 100 also the correction dU = W(Z^) - W(Z0) on the 32 x 32 subband grid (4C = 1024 values per position):
    rank90 = number of singular values of dU (positions x 1024) that hold 90% of its energy;
    share_in = share of the energy of dU at positions inside the GT region (32 x 32, area >= 0.5).
The final embedding of oracle_kn is saved (fp16) for T4: outputs/t2_oracle/<image>_<prompt>.pt.

Usage: python t2_oracle_latent.py <shard> <shards>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import PROMPTS, RESULTS, build_backbone, cases, keep_norm, mask_loss, scores, soft_prob
from wmtta.modules.wavelet import dwt_haar

ARMS = {"oracle_kn": True, "oracle_free": False}
LR, T_MAX, RECORD = 5e-3, 100, (3, 10, 25, 50, 100)
SAVE = Path(__file__).resolve().parent.parent / "outputs" / "t2_oracle"


def box_mask(boxes, h, w):
    m = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        m[int(round(y0)):int(round(y1)) + 1, int(round(x0)):int(round(x1)) + 1] = True
    return m


def measure(prob, case, inside, z, z0):
    s = scores(prob, case["gt"])
    mask = prob.detach().cpu().numpy() > 0.5
    gt = case["gt"]
    size = max(int(gt.sum()), 1)
    s["fn_out_pct"] = 100.0 * float((gt & ~mask & ~inside).sum()) / size
    s["d_rel"] = float(((z - z0).norm(dim=1) / z0.norm(dim=1).clamp_min(1e-8)).mean())
    return s


def correction_stats(z, z0, gt):
    du = (torch.cat(dwt_haar(z), 1) - torch.cat(dwt_haar(z0), 1))[0].flatten(1).T.float()  # [1024 positions, 1024]
    sv = torch.linalg.svdvals(du)
    energy = (sv ** 2).cumsum(0) / (sv ** 2).sum().clamp_min(1e-12)
    region = F.interpolate(torch.from_numpy(gt).float()[None, None], size=(32, 32), mode="area")[0, 0] >= 0.5
    per_pos = du.pow(2).sum(1).cpu()
    return {"rank90": int((energy < 0.9).sum()) + 1, "share_in": float(per_pos[region.flatten()].sum() / per_pos.sum().clamp_min(1e-12)),
            "region_frac": float(region.float().mean())}


def run(backbone, case, keep):
    z0, boxes, h, w = case["z0"], case["boxes"], case["h"], case["w"]
    inside = box_mask(case["native_boxes"], h, w)
    gt = torch.from_numpy(case["gt"]).to(z0.device).float()
    z = torch.nn.Parameter(z0.clone())
    optimizer = torch.optim.Adam([z], lr=LR)
    with torch.no_grad():
        rows = {0: measure(soft_prob(backbone, z0, boxes, h, w), case, inside, z0, z0)}
    for step in range(1, T_MAX + 1):
        decoded = keep_norm(z, z0) if keep else z
        loss = mask_loss(soft_prob(backbone, decoded, boxes, h, w), gt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in RECORD:
            with torch.no_grad():
                final = keep_norm(z, z0) if keep else z.detach()
                rows[step] = measure(soft_prob(backbone, final, boxes, h, w), case, inside, final, z0)
    rows[T_MAX].update(correction_stats(final, z0, case["gt"]))
    g_out = 100.0 * float((case["gt"] & ~inside).sum()) / max(int(case["gt"].sum()), 1)
    return rows, final, g_out


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    SAVE.mkdir(parents=True, exist_ok=True)
    out = []
    for case in cases(backbone, "train", PROMPTS, [0], limit=50, shard=shard, shards=shards):
        for arm, keep in ARMS.items():
            rows, final, g_out = run(backbone, case, keep)
            if arm == "oracle_kn":
                torch.save(final.half().cpu(), SAVE / f"{case['image']}_{case['prompt']}.pt")
            for step, r in rows.items():
                out.append({"arm": arm, "image": case["image"], "prompt": case["prompt"], "step": step, "g_out_pct": g_out, **r})
        print(case["image"], case["prompt"], flush=True)
    keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ("arm", "image", "prompt", "step"), k))
    with open(RESULTS / f"t2_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys, restval="")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
