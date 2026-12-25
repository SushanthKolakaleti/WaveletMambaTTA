"""Loss-candidate check. Stages (each writes CSV files into results/):

    python run.py check                        L1 reproduces the stored E1 rows (2 test images, 5 prompts, seed 0)
    python run.py screen <shard> <shards>      Exp 1 + 2 + gradient check, BKAI training images 0-99, 5 prompts
    python run.py tune <arm> <shard> <shards>  weight sweep of one combination, training images 0-49, pp / lp0.2 / sp0.2, seed 0
    python run.py test <arm> <shard> <shards>  BKAI test, 200 images, 5 prompts, seeds 0, 1, 2, adaptive stop
    python run.py refiner <arm> <refiner> <shard> <shards>   the same test (seed 0 only) with a refiner as the variable (lr 5e-3)

Arms (the variable is Z, lr 2e-3, as in E1):
    L1   CEB-MedSAM (= E1)        LA, LB, LC, LD   one candidate alone        L1A ... L1D   CEB + weight x candidate
"""
import csv
import io
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from common import (PROMPTS, RESULTS, THRESHOLD, adapt, build_backbone, candidate_loss, cases, ceb_loss, gt_loss, grid_prob,
                    keep_norm, scores, stable_seed, to_grid)

ARMS = {"L1": (True, None), "LA": (False, "A"), "LB": (False, "B"), "LC": (False, "C"), "LD": (False, "D"),
        "L1A": (True, "A"), "L1B": (True, "B"), "L1C": (True, "C"), "L1D": (True, "D")}
GRIDS = {"A": [0.1, 1, 10, 100], "B": [0.1, 1, 10, 100], "C": [0.01, 0.1, 1, 10, 100], "D": [0.1, 1, 10, 100]}
RESULTS.mkdir(exist_ok=True)
backbone = build_backbone("medsam", "cuda")


def write(file, rows):
    with open(RESULTS / file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def needs_geometry(arm):
    return ARMS[arm][1] in ("B", "D")


def weight_of(arm):
    if not ARMS[arm][0] or ARMS[arm][1] is None:
        return 1.0
    return json.load(open(RESULTS / f"best_{arm}.json"))["weight"]


def check():
    text = subprocess.run(["git", "show", "E1(CEB-MedSAM-spatial-KL-DCR):results/E1/results.csv"], capture_output=True, text=True, check=True).stdout
    stored = pd.read_csv(io.StringIO(text)).set_index(["image", "prompt", "seed"])
    worst = 0.0
    for case in cases(backbone, "test", PROMPTS, [0], limit=2, geometric=False):
        out = adapt(backbone, case, 0)
        row = stored.loc[(case["image"], case["prompt"], 0)]
        assert out["step"] == row["stop_step"], (case["image"], case["prompt"], out["step"], row["stop_step"])
        worst = max(worst, abs(out["dice"] - row["dice"]))
    print(f"L1 = stored E1: equal stop steps on 10 cases, largest Dice difference {worst:.2e}")


def overlap(prob0, probk, gt):
    m0, mk = prob0.cpu().numpy() > 0.5, probk.cpu().numpy() > 0.5
    fp0, fn0, tp0 = m0 & ~gt, ~m0 & gt, m0 & gt
    return {"fp0": int(fp0.sum()), "fp_shared": int((fp0 & mk & ~gt).sum()), "fn0": int(fn0.sum()), "fn_shared": int((fn0 & ~mk & gt).sum()),
            "tp0": int(tp0.sum()), "tp_kept": int((tp0 & mk).sum()), "dice": scores(probk, gt)["dice"]}


def screen(shard, shards):
    views, consensus, grads = [], [], []
    for case in cases(backbone, "train", PROMPTS, [0, 1, 2], limit=100, shard=shard, shards=shards):
        ident = {"image": case["image"], "prompt": case["prompt"]}
        gt, p0, size = case["gt"], case["prob0"], (case["h"], case["w"])
        for s in (0, 1, 2):
            views.append({**ident, "family": "photometric", "member": f"seed{s}",
                          **overlap(p0, predict(case["views"][s], case["boxes"], size), gt)})
        for k, p in enumerate(case["masks_A"]):
            if k != 2:
                views.append({**ident, "family": "A_prompt", "member": f"box{k}", **overlap(p0, p, gt)})
        for k, p in enumerate(case["masks_B"][1:], start=1):
            views.append({**ident, "family": "B_geometric", "member": f"view{k}", **overlap(p0, p, gt)})
        q = torch.stack(case["masks_A"] + case["masks_B"][1:]).mean(0).cpu().numpy()
        sure = (q >= THRESHOLD) | (q <= 1 - THRESHOLD)
        consensus.append({**ident, "frozen": scores(p0, gt)["dice"],
                          "A_consensus": scores(torch.stack(case["masks_A"]).mean(0), gt)["dice"],
                          "B_consensus": scores(torch.stack(case["masks_B"]).mean(0), gt)["dice"],
                          "D_consensus": scores(torch.from_numpy(q), gt)["dice"],
                          "D_coverage_pct": 100 * sure.mean(), "D_correct_pct": 100 * ((q >= 0.5) == gt)[sure].mean(),
                          "D_fg_correct_pct": 100 * gt[sure & (q >= THRESHOLD)].mean() if (sure & (q >= THRESHOLD)).any() else np.nan})
        grads.append({**ident, **gradient_cosines(case)})
    write(f"screen_views_{shard}.csv", views)
    write(f"screen_consensus_{shard}.csv", consensus)
    write(f"screen_gradients_{shard}.csv", grads)


@torch.no_grad()
def predict(z, boxes, size):
    from common import predict_prob
    return predict_prob(backbone, z, boxes, *size)


def gradient_cosines(case):
    """cos(gradient of each loss, gradient of the ground-truth loss) at Z0: 1 = same direction, 0 = unrelated."""
    z0 = case["z0"]
    gt_grid = to_grid(torch.from_numpy(case["gt"]).cuda())

    def grad(fn):
        z = z0.clone().requires_grad_(True)
        decoded = keep_norm(z, z0)
        return torch.autograd.grad(fn(z, decoded), z)[0].flatten()
    true = grad(lambda z, d: gt_loss(grid_prob(backbone, d, case["boxes"]), gt_grid))
    key = stable_seed(0, case["image"], "mild", "CBES", case["structure"], case["prompt"])
    out = {"CEB": lambda z, d: ceb_loss(z, case, 0, np.random.default_rng(key), torch.Generator(device="cuda").manual_seed(key), d, backbone)}
    for name in "ABCD":
        out[name] = (lambda n: lambda z, d: candidate_loss(n, grid_prob(backbone, d, case["boxes"]), case))(name)
    return {f"cos_{k}": float(F.cosine_similarity(grad(fn), true, dim=0)) for k, fn in out.items()}


def tune(arm, shard, shards):
    ceb, name = ARMS[arm]
    rows = []
    for case in cases(backbone, "train", ("pp", "lp0.2", "sp0.2"), [0], limit=50, shard=shard, shards=shards, geometric=needs_geometry(arm)):
        for weight in GRIDS[name]:
            out = adapt(backbone, case, 0, ceb, name, weight)
            rows.append({"arm": arm, "weight": weight, "image": case["image"], "prompt": case["prompt"], **out})
    write(f"tune_{arm}_{shard}.csv", rows)


def test(arm, shard, shards, refiner=None, seeds=(0, 1, 2)):
    ceb, name = ARMS[arm]
    weight, lr = weight_of(arm), (5e-3 if refiner else 2e-3)
    tag = f"{arm}_{refiner}" if refiner else arm
    rows = []
    for case in cases(backbone, "test", PROMPTS, list(seeds), shard=shard, shards=shards, geometric=needs_geometry(arm)):
        for seed in seeds:
            out = adapt(backbone, case, seed, ceb, name, weight, lr, refiner)
            rows.append({"arm": tag, "weight": weight, "image": case["image"], "prompt": case["prompt"], "seed": seed, **out})
        write(f"test_{tag}_{shard}.csv", rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check()
    elif mode == "screen":
        screen(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "tune":
        tune(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "test":
        test(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "refiner":
        test(sys.argv[2], int(sys.argv[4]), int(sys.argv[5]), refiner=sys.argv[3], seeds=(0,))
