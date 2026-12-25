"""T5: a label-free missed-foreground recovery term, added to the existing objectives.

Recovery target (fixed at Z0, no gradient), from the T5 pre-check (V4):
    gate   e > tau, e = edge occupancy of the frozen mask on the given box (t5_gate.py); tau from t5gate_choice.json
    N      new foreground: proto and not M0 (prototype test of t5_precheck.py), only if the gate is on
    F      confident foreground: P0 >= 0.95
    B      far background: P0 <= 0.05 and outside the box expanded by 50%
    L_MR = BCE(P, 1) over N and F, + BCE(P, 0) over B (one mean over all selected pixels), on the 256 x 256 decoder
           grid, P = max over the boxes of sigmoid(logits). L_MR = 0 when the gate is off (the arm reduces to its base).
Arms:
    T5a  = E1 objective (spatial KL + DCR + 1e-4 EM, variable Z, lr 2e-3)        + w L_MR
    T5b  = H3 mamba objective (wavelet KL + DCR + 1e-4 EM, E9 refiner + LayerNorm, lr 5e-3) + w L_MR
With w = 0, T5a equals E1 and T5b equals H3 mamba (checked by `check`).

Usage:
    python t5_objective.py check
    python t5_objective.py tune <arm> <shard> <shards>      w in {0.1, 1, 10}; training images 0-49, pp/lp0.2/sp0.2, seed 0
    python t5_objective.py test <arm> <shard> <shards>      BKAI test, 5 prompts, seeds 0-2, best w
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

from common import (CFG, PROMPTS, RESULTS, AdaptiveStopping, Variable, alignment_loss, build_backbone, cases, entropy_loss,
                    keep_norm, predict_prob, scores, _wavelet_reference)
from t5_gate import occupancy
from t5_precheck import box_region, prototype_map
from wmtta.losses.wavelet_contrastive import dcr
from wmtta.losses.wavelet_kl import vmf_kl
from wmtta.modules.wavelet import flat_positions
from wmtta.utils import stable_seed

ARMS = {"T5a": ("direct", "spatial", 2e-3), "T5b": ("mamba", "wavelet", 5e-3)}
WEIGHTS = (0.1, 1.0, 10.0)
TAU = json.load(open(RESULTS / "t5gate_choice.json"))["tau"]


def low(mask):
    return F.interpolate(torch.from_numpy(mask).float()[None, None], size=(256, 256), mode="nearest")[0, 0] > 0.5


def recovery_sets(backbone, case):
    """Fixed sets (pos, neg) on the 256 grid, and the gate value."""
    h, w = case["h"], case["w"]
    with torch.no_grad():
        p0 = predict_prob(backbone, case["z0"], case["boxes"], h, w).cpu().numpy()
    m0 = p0 > 0.5
    e = occupancy(m0, case["native_boxes"])
    proto = prototype_map(case["z0"], p0, case["native_boxes"], h, w) if e > TAU else None
    new = (proto & ~m0) if proto is not None else np.zeros_like(m0)
    pos = low(new | (p0 >= 0.95))
    neg = low((p0 <= 0.05) & ~box_region(case["native_boxes"], h, w, 0.5))
    return pos.to(case["z0"].device), neg.to(case["z0"].device), e, bool(new.any())


def recovery_loss(backbone, decoded, boxes, pos, neg):
    p = torch.stack([torch.sigmoid(backbone.decode_logits(decoded, b))[0, 0] for b in boxes]).amax(0).clamp(1e-6, 1 - 1e-6)
    terms = torch.cat([-torch.log(p[pos]), -torch.log(1 - p[neg])])
    return terms.mean() if terms.numel() else p.sum() * 0.0


def run(backbone, case, seed, arm, weight):
    name, objective, lr = ARMS[arm]
    z0, boxes, h, w = case["z0"], case["boxes"], case["h"], case["w"]
    key = (case["structure"], case["prompt"])
    variable = Variable(name, z0, stable_seed(seed, case["image"], *key, "phi"))
    noise = stable_seed(seed, case["image"], "mild", "CBES", *key)
    rng, generator = np.random.default_rng(noise), torch.Generator(device=z0.device).manual_seed(noise)
    view = case["views"][seed]
    mu_b = F.normalize(flat_positions(view), dim=1)
    ref = _wavelet_reference(CFG, z0, view) if objective == "wavelet" else None
    pos, neg, e, active = recovery_sets(backbone, case) if weight > 0 else (None, None, 0.0, False)
    optimizer = torch.optim.Adam(variable.parameters(), lr=lr)
    stopper = AdaptiveStopping(CFG["stopping"]["theta"], CFG["stopping"]["run"], True)
    previous = predict_prob(backbone, z0, boxes, h, w) > 0.5
    for step in range(1, CFG["stopping"]["t_max"] + 1):
        z, bands = variable()
        decoded = keep_norm(z, z0)
        if objective == "spatial":
            mu_e = F.normalize(flat_positions(z), dim=1)
            loss = vmf_kl(mu_e, mu_b, CFG["kappa_e"], CFG["kappa_b"]) + dcr(mu_e, mu_b, CFG["kappa_e"], CFG["kappa_b"], rng, generator)
        else:
            kl, contrast = alignment_loss(bands, ref, rng, generator)
            loss = kl + contrast
        loss = loss + CFG["lambda_em"] * sum(entropy_loss(backbone.decode_logits(decoded, b), CFG["alpha"], CFG["em_mode"]) for b in boxes)
        if active:
            loss = loss + weight * recovery_loss(backbone, decoded, boxes, pos, neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            prob = predict_prob(backbone, keep_norm(variable()[0], z0), boxes, h, w)
        current = prob > 0.5
        ended = stopper.update(current, previous)
        previous = current
        if ended:
            break
    return {"stop_step": step, "gate": e, "active": active, **scores(prob, case["gt"])}


def write(file, rows):
    with open(RESULTS / file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check(backbone):
    """w = 0 must reproduce the stored E1 rows (T5a) and the stored H3 mamba rows (T5b)."""
    stored = {
        "T5a": ("E1(CEB-MedSAM-spatial-KL-DCR)", "results/E1/results.csv", "stop_step"),
        "T5b": ("H3(Architectural-advantage-hypothesis)", "novelty/results/test_mamba.csv", "stop_step"),
    }
    for arm, (branch, path, step_col) in stored.items():
        text = subprocess.run(["git", "show", f"{branch}:{path}"], capture_output=True, text=True, check=True).stdout
        table = pd.read_csv(io.StringIO(text)).set_index(["image", "prompt", "seed"])
        worst = 0.0
        for case in cases(backbone, "test", PROMPTS, [0], limit=2):
            out = run(backbone, case, 0, arm, 0.0)
            row = table.loc[(case["image"], case["prompt"], 0)]
            assert out["stop_step"] == row[step_col], (arm, case["image"], case["prompt"], out["stop_step"], row[step_col])
            worst = max(worst, abs(out["dice"] - row["dice"]))
        print(f"{arm} with w = 0 equals the stored rows on 10 cases; largest Dice difference {worst:.2e}", flush=True)


def tune(backbone, arm, shard, shards):
    rows = []
    for case in cases(backbone, "train", ("pp", "lp0.2", "sp0.2"), [0], limit=50, shard=shard, shards=shards):
        for weight in WEIGHTS:
            rows.append({"arm": arm, "weight": weight, "image": case["image"], "prompt": case["prompt"], **run(backbone, case, 0, arm, weight)})
    write(f"t5_tune_{arm}_{shard}.csv", rows)


def test(backbone, arm, shard, shards):
    weight = json.load(open(RESULTS / f"t5_best_{arm}.json"))["weight"]
    rows = []
    for case in cases(backbone, "test", PROMPTS, [0, 1, 2], shard=shard, shards=shards):
        for seed in (0, 1, 2):
            rows.append({"arm": arm, "weight": weight, "image": case["image"], "prompt": case["prompt"], "seed": seed,
                         **run(backbone, case, seed, arm, weight)})
        write(f"t5_test_{arm}_{shard}.csv", rows)


if __name__ == "__main__":
    model = build_backbone("medsam", "cuda")
    mode = sys.argv[1]
    if mode == "check":
        check(model)
    elif mode == "tune":
        tune(model, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "test":
        test(model, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
