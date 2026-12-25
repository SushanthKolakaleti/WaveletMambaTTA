"""T5 pre-check, step 2: the prototype target (V1) with a label-free gate (V4). Offline, no optimization.

The pre-check (t5_precheck.py) failed: V1-V3 add missed polyp on shrunk boxes but add extra pixels on perfect and
loose boxes. V4 adds the V1 labels only when the box cuts the object.

Gate: edge occupancy e = share of the pixels on the border of the given box that the frozen mask M0 covers
(maximum over the boxes of a structure). A box that cuts the polyp leaves M0 along its sides (high e); a tight or
loose box touches M0 at a few points (low e).
    V4: T = M0 or proto  if e > tau,  else T = M0.
tau is chosen on BKAI training images 0-99 (highest mean target Dice over the five prompts, tau in 0.05 ... 0.95).
The pass rule of the pre-check is then applied on training images 100-199 only (not used before):
    (a) Dice beats frozen on sp0.1 and on sp0.2 (paired 95% CI > 0);
    (b) on pp, lp0.1 and lp0.2 not more than 0.5 points below frozen.

Usage: python t5_gate.py <shard> <shards>   (writes rows for images 0-199; selection and the rule: t5_gate_summary.py)
"""
import csv
import sys

import numpy as np
import torch

from common import PROMPTS, RESULTS, build_backbone, cases, soft_prob
from t5_precheck import prototype_map, score


def occupancy(m0, boxes):
    best = 0.0
    for x0, y0, x1, y1 in boxes:
        a, b, c, d = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        border = np.concatenate([m0[b, a:c + 1], m0[d, a:c + 1], m0[b:d + 1, a], m0[b:d + 1, c]])
        best = max(best, float(border.mean()) if border.size else 0.0)
    return best


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    rows = []
    for case in cases(backbone, "train", PROMPTS, [0], limit=200, shard=shard, shards=shards):
        h, w, gt = case["h"], case["w"], case["gt"]
        with torch.no_grad():
            p0 = soft_prob(backbone, case["z0"], case["boxes"], h, w).cpu().numpy()
        m0 = p0 > 0.5
        proto = prototype_map(case["z0"], p0, case["native_boxes"], h, w)
        t = m0 | proto if proto is not None else m0
        rows.append({"image": case["image"], "prompt": case["prompt"], "occupancy": occupancy(m0, case["native_boxes"]),
                     **{f"frozen_{k}": v for k, v in score(m0, m0, gt).items()},
                     **{f"v1_{k}": v for k, v in score(t, m0, gt).items()}, "index": case["index"]})
        print(case["image"], case["prompt"], flush=True)
    with open(RESULTS / f"t5gate_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
