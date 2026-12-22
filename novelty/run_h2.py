"""H2: does the label-free objective give Mamba enough information to learn useful corrections?

Variable and optimizer stay the same. Only the guidance changes:
    second_view   KL + DCR align to the augmented view Z' (the project's objective)
    own           KL + DCR align to the image's own embedding Z0 (control: adds no new information)
    corrected     KL + DCR align to Z*, an embedding already corrected with the ground truth (same loss form)
    ground_truth  BCE + Dice on the true mask (upper reference)
Each guidance runs for `mamba` (normalized, lr 2e-3) and `direct` (Z itself, lr 5e-3). 100 fixed steps, seed 0,
first 50 training images, prompts pp, lp0.2, sp0.2. Z* is the result of `direct` + ground_truth.

Two measurements on the frozen model:
    grad_cos      cosine between the label-free gradient and the ground-truth gradient at Z0 (1 = same, 0 = unrelated)
    fn/fp_shared  share of the frozen model's missed / extra pixels that the second view also gets wrong

Decision rule (fixed before the run), paired Dice for `mamba`, 95% bootstrap CI:
    corrected > second_view   the information in the target is the limit, not the loss form or Mamba
    second_view > own         the second view adds useful information
H2 (the label-free objective is sufficient) is rejected if corrected - second_view lies above 0.

    python run_h2.py <shard> <shards>
"""
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from common import (CFG, RESULTS, _wavelet_reference, adapt, alignment_loss, build_backbone, cases, dwt_haar,
                    entropy_loss, keep_norm, mask_loss, predict_prob, scores, soft_prob, stable_seed)

shard, shards = int(sys.argv[1]), int(sys.argv[2])
LIMIT = int(os.environ.get("LIMIT", 0))
out = (RESULTS.parent / "smoke") if LIMIT else RESULTS
out.mkdir(exist_ok=True)
RATE = {"mamba": 2e-3, "direct": 5e-3}
STEPS = (3, 10, 25, 50, 100)
backbone = build_backbone("medsam", "cuda")


def write(file, rows):
    with open(out / file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def gradient_cosine(case):
    z0, boxes = case["z0"], case["boxes"]
    key = stable_seed(0, case["image"], "mild", "CBES", case["structure"], case["prompt"])
    z = z0.clone().requires_grad_(True)
    ref = _wavelet_reference(CFG, z0, case["views"][0])
    kl, contrast = alignment_loss(dwt_haar(z), ref, np.random.default_rng(key), torch.Generator(device="cuda").manual_seed(key))
    entropy = sum(entropy_loss(backbone.decode_logits(keep_norm(z, z0), b), CFG["alpha"], CFG["em_mode"]) for b in boxes)
    free = torch.autograd.grad(kl + contrast + CFG["lambda_em"] * entropy, z)[0]
    z = z0.clone().requires_grad_(True)
    true = torch.autograd.grad(mask_loss(soft_prob(backbone, keep_norm(z, z0), boxes, case["h"], case["w"]),
                                         torch.from_numpy(case["gt"]).cuda().float()), z)[0]
    return float(F.cosine_similarity(free.flatten(), true.flatten(), dim=0))


runs, frozen = [], []
for case in cases(backbone, "train", ("pp", "lp0.2", "sp0.2"), [0], limit=LIMIT or 50, shard=shard, shards=shards):
    gt, size = case["gt"], (case["h"], case["w"])
    mask0 = (predict_prob(backbone, case["z0"], case["boxes"], *size) > 0.5).cpu().numpy()
    prob_view = predict_prob(backbone, case["views"][0], case["boxes"], *size)
    mask1 = (prob_view > 0.5).cpu().numpy()
    fn, fp = gt & ~mask0, ~gt & mask0
    base = scores(predict_prob(backbone, case["z0"], case["boxes"], *size), gt)
    ident = {"image": case["image"], "prompt": case["prompt"]}
    frozen.append({**ident, **base, "dice_second_view": scores(prob_view, gt)["dice"],
                   "fn_px": int(fn.sum()), "fn_shared_px": int((fn & ~mask1).sum()),
                   "fp_px": int(fp.sum()), "fp_shared_px": int((fp & mask1).sum()), "grad_cos": gradient_cosine(case)})
    corrected = None
    for guidance in ("ground_truth", "second_view", "own", "corrected"):
        for name in ("direct", "mamba"):
            target = {"own": case["z0"], "corrected": corrected}.get(guidance)
            r = adapt(backbone, case, 0, name, RATE[name], target=target, supervised=guidance == "ground_truth",
                      stop=False, record=STEPS)
            if guidance == "ground_truth" and name == "direct":
                corrected = r["z"].detach()
            for s, v in r["records"].items():
                kl, contrast = r["losses"].get(s, (float("nan"),) * 2)
                runs.append({**ident, "guidance": guidance, "variable": name, "step": s, **v, "base_dice": base["dice"],
                             "kl": kl, "dcr": contrast, "kl_start": r["losses"].get(1, (float("nan"),) * 2)[0],
                             "dcr_start": r["losses"].get(1, (float("nan"),) * 2)[1]})
    write(f"runs_{shard}.csv", runs)
    write(f"frozen_{shard}.csv", frozen)
    print(case["image"], case["prompt"], flush=True)
print("done", flush=True)
