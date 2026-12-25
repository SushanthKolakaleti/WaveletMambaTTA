"""T5 pre-check: label-free targets that add missed foreground. Offline, no optimization.

Data: BKAI training images 0-99, 5 prompts, seed 0 (500 cases). Ground truth only scores the targets.
Sources (label-free, from frozen MedSAM only):
    M0     frozen mask from the given box b.
    M_exp  frozen mask from b expanded by 20% of its size on each side (the lp0.2 rule applied to b).
    proto  embedding prototype test on the 64 x 64 grid of Z0 (unit vectors z_i):
             f = mean of z_i where P0 >= 0.95 (confident foreground),
             q = mean of z_i where P0 <= 0.05 and outside b expanded by 50% (far background),
             proto_i = [cos(z_i, f) > cos(z_i, q)], kept only inside b expanded by 50%.
Targets (foreground sets; background = the rest):
    V1 proto      T = M0 or proto
    V2 expand     T = M0 or M_exp
    V3 both       T = M0 or (M_exp and proto)
Scores per case: Dice(T, G); recovered = |FN0 and T| / |FN0|; added_fp = |T \\ M0 \\ G| / |G|;
precision = |(T \\ M0) and G| / |T \\ M0| (share of new foreground labels that are polyp).

Rule (fixed before the run): a target passes if (a) its Dice beats frozen on sp0.1 and on sp0.2 (paired 95% CI > 0)
and (b) on pp, lp0.1 and lp0.2 it is not more than 0.5 points below frozen. Among passing targets, the one with the
highest mean Dice over the five prompts goes to the T5 run.

Usage: python t5_precheck.py <shard> <shards>
"""
import csv
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import PROMPTS, RESULTS, build_backbone, cases, soft_prob
from wmtta.datasets.prompts import perturb_box


def box_region(boxes, h, w, grow, size=None):
    """Union of the boxes, each side moved out by `grow` x box size; on a size x size grid if size is given."""
    m = np.zeros((h, w), bool) if size is None else np.zeros((size, size), bool)
    for x0, y0, x1, y1 in boxes:
        dx, dy = grow * (x1 - x0), grow * (y1 - y0)
        a = [max(x0 - dx, 0), max(y0 - dy, 0), min(x1 + dx, w - 1), min(y1 + dy, h - 1)]
        if size is not None:
            a = [a[0] * size / w, a[1] * size / h, a[2] * size / w, a[3] * size / h]
        m[int(a[1]):int(np.ceil(a[3])) + 1, int(a[0]):int(np.ceil(a[2])) + 1] = True
    return m


def prototype_map(z0, p0, boxes, h, w):
    """proto on the native grid (bool), or None if a prototype is missing."""
    z = F.normalize(z0[0].flatten(1).T, dim=1)  # [4096, 256]
    p64 = F.interpolate(torch.from_numpy(p0).float()[None, None], size=(64, 64), mode="area")[0, 0].flatten().to(z.device)
    far = torch.from_numpy(~box_region(boxes, h, w, 0.5, 64)).flatten().to(z.device)
    fg, bg = p64 >= 0.95, (p64 <= 0.05) & far
    if fg.sum() == 0 or bg.sum() == 0:
        return None
    f, q = F.normalize(z[fg].mean(0), dim=0), F.normalize(z[bg].mean(0), dim=0)
    test = ((z @ f) > (z @ q)).float().reshape(1, 1, 64, 64)
    native = F.interpolate(test, size=(h, w), mode="nearest")[0, 0].cpu().numpy() > 0.5
    return native & box_region(boxes, h, w, 0.5)


def score(t, m0, gt):
    size, fn0, new = max(int(gt.sum()), 1), gt & ~m0, t & ~m0
    return {"dice": 200.0 * float((t & gt).sum()) / max(int(t.sum() + gt.sum()), 1),
            "recovered": 100.0 * float((fn0 & t).sum()) / max(int(fn0.sum()), 1) if fn0.any() else np.nan,
            "added_fp": 100.0 * float((new & ~gt).sum()) / size,
            "precision": 100.0 * float((new & gt).sum()) / int(new.sum()) if new.any() else np.nan}


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    rows = []
    for case in cases(backbone, "train", PROMPTS, [0], limit=100, shard=shard, shards=shards):
        h, w, gt = case["h"], case["w"], case["gt"]
        with torch.no_grad():
            p0 = soft_prob(backbone, case["z0"], case["boxes"], h, w).cpu().numpy()
            big = [perturb_box(b, "lp0.2", w, h) for b in case["native_boxes"]]
            m_exp = soft_prob(backbone, case["z0"], [backbone.box_transform(b, h, w) for b in big], h, w).cpu().numpy() > 0.5
        m0 = p0 > 0.5
        proto = prototype_map(case["z0"], p0, case["native_boxes"], h, w)
        if proto is None:
            proto = np.zeros_like(m0)
        targets = {"frozen": m0, "V1_proto": m0 | proto, "V2_expand": m0 | m_exp, "V3_both": m0 | (m_exp & proto)}
        for name, t in targets.items():
            rows.append({"target": name, "image": case["image"], "prompt": case["prompt"], **score(t, m0, gt)})
        print(case["image"], case["prompt"], flush=True)
    with open(RESULTS / f"t5pre_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["target", "image", "prompt", "dice", "recovered", "added_fp", "precision"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
