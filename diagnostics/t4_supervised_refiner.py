"""T4: can the refiner learn, per image, the correction that direct optimization reaches with a correct signal?

Data: the T2 cases (BKAI training images 0-49, 5 prompts, seed 0; 250 cases). Adam, lr 5e-3, 100 fixed steps.
Variables: direct (Z), mamba (E9 refiner + LayerNorm), mamba_original (E9 refiner), linear (+ LayerNorm).
Signals (both use labels; diagnostic only):
    mask     BCE + Dice on the ground-truth mask (as T2)
    latent   match the T2 oracle embedding: L = ||W(Z^) - W(Z*)||^2 / ||W(Z*) - W(Z0)||^2 (refiners only)
Records at steps 3, 10, 25, 50, 100: Dice, FN%, FP%; for `latent` also the relative error e_lat = sqrt(L).
first95 = first recorded step with Dice >= 95 (101 if never).

Usage: python t4_supervised_refiner.py <shard> <shards>
"""
import csv
import sys
from pathlib import Path

import torch

from common import PROMPTS, RESULTS, Variable, adapt, build_backbone, cases, keep_norm, scores, soft_prob
from wmtta.modules.wavelet import dwt_haar

ORACLE = Path(__file__).resolve().parent.parent / "outputs" / "t2_oracle"
LR, T_MAX, RECORD = 5e-3, 100, (3, 10, 25, 50, 100)
VARIABLES = ("direct", "mamba", "mamba_original", "linear")


def latent_fit(backbone, case, name, z_star):
    z0 = case["z0"]
    variable = Variable(name, z0, 0)
    target = torch.cat(dwt_haar(z_star), 1)
    base = torch.cat(dwt_haar(z0), 1)
    scale = (target - base).pow(2).sum()
    optimizer = torch.optim.Adam(variable.parameters(), lr=LR)
    records = {}
    for step in range(1, T_MAX + 1):
        z, _ = variable()
        loss = (torch.cat(dwt_haar(keep_norm(z, z0)), 1) - target).pow(2).sum() / scale
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in RECORD:
            with torch.no_grad():
                final = keep_norm(variable()[0], z0)
                e = float(((torch.cat(dwt_haar(final), 1) - target).pow(2).sum() / scale).sqrt())
                records[step] = {**scores(soft_prob(backbone, final, case["boxes"], case["h"], case["w"]), case["gt"]), "e_lat": e}
    return records


def main(shard, shards):
    backbone = build_backbone("medsam", "cuda")
    rows = []
    for case in cases(backbone, "train", PROMPTS, [0], limit=50, shard=shard, shards=shards):
        z_star = torch.load(ORACLE / f"{case['image']}_{case['prompt']}.pt").to(case["z0"].device).float()
        runs = [(v, "mask", adapt(backbone, case, 0, v, LR, supervised=True, stop=False, record=RECORD)["records"]) for v in VARIABLES]
        runs += [(v, "latent", latent_fit(backbone, case, v, z_star)) for v in VARIABLES if v != "direct"]
        for variable, signal, records in runs:
            first = next((s for s in RECORD if records[s]["dice"] >= 95), 101)
            for step, r in records.items():
                rows.append({"variable": variable, "signal": signal, "image": case["image"], "prompt": case["prompt"],
                             "step": step, "first95": first, **r})
        print(case["image"], case["prompt"], flush=True)
    keys = ["variable", "signal", "image", "prompt", "step", "first95", "dice", "fn_pct", "fp_pct", "e_lat"]
    with open(RESULTS / f"t4_{shard}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys, restval="")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
