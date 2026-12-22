"""H1: to correct position i, does a refiner need other positions beyond what MedSAM already put into z_i?

One refiner per run is trained with the ground truth on BKAI training images and tested on images it has not seen.
(Per-image fitting cannot answer H1: with the ground truth, any refiner can memorize one image.)
The refiner reads only the embedding, never the box. The box goes to the frozen decoder.

    linear, mamba_local       see only position i
    cnn                       sees its 3 x 3 neighbours
    mamba                     sees all positions, in spatial order
    mamba_shuffled            sees all positions, in a random order drawn again for every image

Training images 0-699, validation 700-799 (chooses the learning rate, seed 0), test: the 200 test images.
10 epochs, 4 images per step, one random prompt per image, Adam with cosine decay, BCE + Dice loss.

Decision rule (fixed before the run), paired test Dice averaged over prompts and 3 seeds, 95% bootstrap CI:
    mamba > mamba_local       other positions hold useful information that z_i does not already hold
    mamba > mamba_shuffled    their spatial arrangement matters
H1 is supported if mamba - mamba_local lies above 0.

    python run_h1.py cache            encode all images once
    python run_h1.py <refiner>
"""
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from common import (PROMPTS, RESULTS, build, build_backbone, dwt_haar, get_samples, idwt_haar, keep_norm, mask_loss,
                    perturb_box, predict_prob, scores, stable_seed)

LIMIT = int(os.environ.get("LIMIT", 0))
CACHE = RESULTS.parents[1] / "outputs" / ("h1_cache_smoke" if LIMIT else "h1_cache")
out = (RESULTS.parent / "smoke") if LIMIT else RESULTS
out.mkdir(exist_ok=True)
EPOCHS, BATCH, RATES = (1 if LIMIT else 10), 4, [3e-4, 1e-3, 3e-3]
backbone = build_backbone("medsam", "cuda")


def boxes_of(item, prompt):
    h, w = item["gt"].shape
    return [backbone.box_transform(perturb_box(b, prompt, w, h, np.random.default_rng(
        stable_seed(item["image"], "polyp", prompt, k))), h, w) for k, b in enumerate(item["boxes"])]


def make_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        items = []
        for n, (_, name, image, targets, box_fn) in enumerate(get_samples("bkai", split)):
            if LIMIT and n >= LIMIT:
                break
            gt = targets["polyp"].astype(bool)
            if not gt.any() or not box_fn(gt):
                continue
            z = backbone.encode(backbone.preprocess(image))
            low = F.interpolate(torch.from_numpy(gt)[None, None].float(), (256, 256), mode="area")[0, 0] > 0.5
            items.append({"image": name, "index": n, "z": z.cpu(), "gt": gt, "low": low, "boxes": box_fn(gt)})
        torch.save(items, CACHE / f"{split}.pt")
        print(split, len(items), flush=True)


def decode_batch(z, boxes):
    """One box per row of z -> logits [N, 1, 256, 256]. Same call as backbone.decode_logits, for different boxes."""
    model = backbone.model
    with torch.no_grad():
        sparse, dense = model.prompt_encoder(points=None, boxes=torch.as_tensor(np.stack(boxes), device="cuda").float()[:, None], masks=None)
        position = model.prompt_encoder.get_dense_pe()
    return model.mask_decoder(image_embeddings=z, image_pe=position, sparse_prompt_embeddings=sparse,
                              dense_prompt_embeddings=dense, multimask_output=False)[0]


def refine(refiner, z0):
    if refiner.name == "mamba_shuffled":
        refiner.permutation = torch.randperm(1024, generator=refiner.order)
    return keep_norm(idwt_haar(refiner(dwt_haar(z0))), z0)


def train(name, rate, seed, items):
    refiner = build(name, stable_seed(seed, "h1"))
    refiner.order = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=rate)
    total = EPOCHS * (len(items) // BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(total, 1))
    for _ in range(EPOCHS):
        order = rng.permutation(len(items))
        for i in range(len(items) // BATCH):
            batch = [items[j] for j in order[i * BATCH:(i + 1) * BATCH]]
            z = refine(refiner, torch.cat([b["z"] for b in batch]).cuda())
            boxes = [boxes_of(b, PROMPTS[rng.integers(len(PROMPTS))]) for b in batch]
            owner = [k for k, group in enumerate(boxes) for _ in group]
            prob = decode_batch(z[owner], [b for group in boxes for b in group]).sigmoid()[:, 0]
            owner = torch.tensor(owner, device="cuda")
            loss = sum(mask_loss(prob[owner == k].amax(0), b["low"].cuda().float()) for k, b in enumerate(batch)) / len(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return refiner.eval()


@torch.no_grad()
def evaluate(refiner, items):
    if refiner is not None and refiner.name == "mamba_shuffled":
        refiner.order = torch.Generator().manual_seed(12345)
    rows = []
    for item in items:
        z0 = item["z"].cuda()
        z = z0 if refiner is None else refine(refiner, z0)
        for prompt in PROMPTS:
            rows.append({"image": item["image"], "prompt": prompt,
                         **scores(predict_prob(backbone, z, boxes_of(item, prompt), *item["gt"].shape), item["gt"])})
    return rows


def write(file, rows):
    with open(out / file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if sys.argv[1] == "cache":
    make_cache()
    sys.exit()

name = sys.argv[1]
items, test = torch.load(CACHE / "train.pt", weights_only=False), torch.load(CACHE / "test.pt", weights_only=False)
cut = max(LIMIT - 2, 1) if LIMIT else 700
fit, val = [i for i in items if i["index"] < cut], [i for i in items if i["index"] >= cut]
if name == "check":
    a = decode_batch(torch.cat([items[0]["z"], items[1]["z"]]).cuda(), [boxes_of(items[0], "pp")[0], boxes_of(items[1], "pp")[0]])
    b = torch.cat([backbone.decode_logits(i["z"].cuda(), boxes_of(i, "pp")[0]) for i in items[:2]])
    print("batched decoder equals single decoder, max difference:", float((a - b).abs().max()))
    sys.exit()
if name == "frozen":
    write("test_frozen.csv", [{"refiner": "frozen", "lr": 0, "seed": 0, **r} for r in evaluate(None, test)])
    write("tuning_frozen.csv", [{"refiner": "frozen", "lr": 0, "val_dice": float(np.mean([r["dice"] for r in evaluate(None, val)]))}])
    sys.exit()
tuning, trained = [], {}
for rate in RATES:
    trained[rate] = train(name, rate, 0, fit)
    tuning.append({"refiner": name, "lr": rate, "val_dice": float(np.mean([r["dice"] for r in evaluate(trained[rate], val)]))})
    print(tuning[-1], flush=True)
write(f"tuning_{name}.csv", tuning)
best = max(tuning, key=lambda r: r["val_dice"])["lr"]
json.dump({"lr": best}, open(out / f"best_{name}.json", "w"))
rows = []
for seed in (0, 1, 2):
    refiner = trained[best] if seed == 0 else train(name, best, seed, fit)
    rows += [{"refiner": name, "lr": best, "seed": seed, **r} for r in evaluate(refiner, test)]
    write(f"test_{name}.csv", rows)
    print("test seed", seed, flush=True)
print("done", flush=True)
