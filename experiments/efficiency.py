"""Cost of one adaptation step per arm: trainable parameters, time per step, peak GPU memory.

    python experiments/efficiency.py --arms E1 E4 E5 E6 E7 E8 E9

Uses one real image (first BKAI test image) and a perfect box, fixed 20 steps (no early stop).
The image encoder runs twice per image whatever the arm, so it is not included in the step time.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmtta.adaptation.engine import adapt  # noqa: E402
from wmtta.adaptation.views import augmented_view  # noqa: E402
from wmtta.backbones import build_backbone  # noqa: E402
from wmtta.datasets import get_samples  # noqa: E402
from wmtta.utils import load_config  # noqa: E402

STEPS = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--backbone", default="medsam")
    args = parser.parse_args()
    backbone = build_backbone(args.backbone)
    _, _, image, targets, box_fn = next(iter(get_samples("bkai")))
    gt = next(iter(targets.values()))
    height, width = image.shape[:2]
    x = backbone.preprocess(image)
    z0, z_view = backbone.encode(x), backbone.encode(augmented_view(x, torch.Generator().manual_seed(0)))
    boxes = [backbone.box_transform(b, height, width) for b in box_fn(gt)]
    print("| Arm | Trainable parameters | ms / step | Peak GPU memory (MB) |\n|---|---|---|---|")
    for arm in args.arms:
        cfg = load_config(arm, {"stopping": {"adaptive": False, "t_max": STEPS}, "lambda_r": 1.0})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.time()
        result = adapt(backbone, z0, z_view, boxes, cfg, np.random.default_rng(0),
                       torch.Generator(device=z0.device).manual_seed(0), height, width)
        torch.cuda.synchronize()
        ms = (time.time() - tick) / max(result["stop_step"], 1) * 1000
        print(f"| {arm} | {result['trainable_params']:,} | {ms:.1f} | {torch.cuda.max_memory_allocated() / 2**20:.0f} |")


if __name__ == "__main__":
    main()
