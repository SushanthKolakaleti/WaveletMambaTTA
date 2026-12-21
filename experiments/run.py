"""Run one arm on one dataset with one backbone. One row per image, structure, prompt and seed.

Usage (from the project root):
    python experiments/run.py --arm E1 --dataset bkai
    python experiments/run.py --arm E9 --dataset bkai --limit 20 --tag e9_bkai_smoke
    python experiments/run.py --arm E9 --dataset bkai --set lr=1e-3 --set refiner.hidden_dim=64 --tag e9_lr1e-3
    python experiments/run.py --arm E1 --dataset bkai --resume        # continue after a crash or reboot

Output: outputs/<tag>/results.csv and outputs/<tag>/config.json (tag default: <arm>_<backbone>_<dataset>).
Seeds: the augmented view of seed s uses stable_seed(s, image, "mild") and the vMF noise uses
stable_seed(s, image, "mild", "CBES", structure, prompt), as in CEB-MedSAM, so all arms pair image by image.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmtta.adaptation.engine import adapt  # noqa: E402
from wmtta.adaptation.views import augmented_view  # noqa: E402
from wmtta.backbones import build_backbone  # noqa: E402
from wmtta.datasets import get_samples  # noqa: E402
from wmtta.datasets.prompts import perturb_box  # noqa: E402
from wmtta.evaluation.metrics import all_metrics  # noqa: E402
from wmtta.utils import OUTPUTS, load_config, stable_seed  # noqa: E402

FIELDS = ["dataset", "split", "backbone", "arm", "domain", "image", "structure", "prompt", "seed", "checkpoint",
          "stop_step", "dice", "iou", "asd", "hd95", "ece", "brier", "fn_pct", "fp_pct", "dz_cos",
          "d_LL", "d_LH", "d_HL", "d_HH", "seconds", "peak_mem_mb", "trainable_params"]


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, help="arm ID (configs/arms/<ID>.yaml) or a path to a YAML file")
    parser.add_argument("--dataset", choices=("bkai", "fundus", "scgm"), required=True)
    parser.add_argument("--split", default="test", help="bkai: test or train (tuning); fundus: test")
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--seeds", default=None, help="comma list; default from the config")
    parser.add_argument("--prompts", default=None, help="comma list; default from the config")
    parser.add_argument("--limit", type=int, default=None, help="first N images only")
    parser.add_argument("--set", action="append", help="config override key=value (dotted keys)")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    if args.backbone:
        overrides["backbone"] = args.backbone
    cfg = load_config(args.arm, overrides)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    prompts = args.prompts.split(",") if args.prompts else cfg["prompts"][args.dataset]
    out = OUTPUTS / (args.tag or f"{cfg['arm']}_{cfg['backbone']}_{args.dataset}")
    os.makedirs(out, exist_ok=True)
    json.dump(cfg | {"run": vars(args), "seeds_used": seeds, "prompts_used": prompts},
              open(out / "config.json", "w"), indent=2)

    done = set()
    path = out / "results.csv"
    if args.resume and path.exists():
        with open(path) as f:
            done = {(r["image"], r["structure"], r["prompt"], int(r["seed"])) for r in csv.DictReader(f)}
    handle = open(path, "a" if done else "w", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if not done:
        writer.writeheader()

    backbone = build_backbone(cfg["backbone"], args.device)
    needs_view = cfg["variable"] != "none"
    start = time.time()
    for count, (domain, name, image, targets, box_fn) in enumerate(get_samples(args.dataset, args.split), start=1):
        if args.limit and count > args.limit:
            break
        height, width = image.shape[:2]
        x = backbone.preprocess(image)
        z0 = backbone.encode(x)
        views = {}
        if needs_view:
            for s in seeds:
                generator = torch.Generator().manual_seed(stable_seed(s, name, "mild"))
                views[s] = backbone.encode(augmented_view(x, generator))
        for structure, gt in targets.items():
            if not gt.any() or not box_fn(gt):
                continue
            for prompt in prompts:
                boxes = []
                for k, box in enumerate(box_fn(gt)):
                    rng = np.random.default_rng(stable_seed(name, structure, prompt, k))
                    boxes.append(backbone.box_transform(perturb_box(box, prompt, width, height, rng), height, width))
                for seed in seeds:
                    if (name, structure, prompt, seed) in done:
                        continue
                    rs = stable_seed(seed, name, "mild", "CBES", structure, prompt)
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.time()
                    result = adapt(backbone, z0, views.get(seed), boxes, cfg, np.random.default_rng(rs),
                                   torch.Generator(device=z0.device).manual_seed(rs), height, width,
                                   init_seed=stable_seed(seed, name, structure, prompt, "phi"))
                    seconds = time.time() - tick
                    common = dict(dataset=args.dataset, split=args.split, backbone=cfg["backbone"], arm=cfg["arm"],
                                  domain=domain, image=name, structure=structure, prompt=prompt, seed=seed,
                                  seconds=round(seconds, 3),
                                  peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                                  trainable_params=result["trainable_params"], **result["change"])
                    # Fixed-step check: one row per recorded step. Normal run: one row at the stop step.
                    snapshots = sorted(result["probs_at"].items()) or [("", result["prob"])]
                    for checkpoint, prob in snapshots:
                        step = checkpoint if checkpoint != "" else result["stop_step"]
                        writer.writerow(common | dict(checkpoint=checkpoint, stop_step=step,
                                                      **all_metrics(prob.float().cpu().numpy(), gt)))
        handle.flush()
        if count % 10 == 0:
            print(f"{count} images, {time.time() - start:.0f}s", flush=True)
    handle.close()
    print(f"done {out} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
