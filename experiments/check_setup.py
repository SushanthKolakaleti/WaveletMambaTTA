"""Prerequisite checks on real MedSAM embeddings (implementation order, deck slide "Implementation Order").

Step 3: exact embedding reconstruction after DWT and IDWT.
Step 7: before adaptation, every arm gives the frozen MedSAM prediction (zero-init residual).
Step 1 (optional, --repro N): E1 on the first N BKAI test images, prompt pp, seed 0, against the
        stored CEB-MedSAM rows (method CBES of LatentCompression E12).

    python experiments/check_setup.py
    python experiments/check_setup.py --repro 5 --e12 ../LatentCompression/outputs/e12_bkai/results.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wmtta.adaptation.engine import adapt, build_variable, predict_prob  # noqa: E402
from wmtta.adaptation.views import augmented_view  # noqa: E402
from wmtta.backbones import build_backbone  # noqa: E402
from wmtta.datasets import get_samples  # noqa: E402
from wmtta.evaluation.metrics import all_metrics  # noqa: E402
from wmtta.modules.wavelet import dwt_haar, idwt_haar  # noqa: E402
from wmtta.utils import CONFIGS, load_config, stable_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repro", type=int, default=0)
    parser.add_argument("--e12", default=None)
    args = parser.parse_args()
    backbone = build_backbone("medsam")
    samples = get_samples("bkai")
    _, name, image, targets, box_fn = next(iter(samples))
    gt = targets["polyp"]
    height, width = image.shape[:2]
    x = backbone.preprocess(image)
    z0 = backbone.encode(x)
    z_view = backbone.encode(augmented_view(x, torch.Generator().manual_seed(stable_seed(0, name, "mild"))))
    boxes = [backbone.box_transform(b, height, width) for b in box_fn(gt)]

    print(f"image {name}: embedding {tuple(z0.shape)}, subband {tuple(dwt_haar(z0)[0].shape)}")
    error = (idwt_haar(dwt_haar(z0)) - z0).abs().max().item()
    print(f"[step 3] max |IDWT(DWT(Z0)) - Z0| = {error:.2e} (max |Z0| = {z0.abs().max().item():.2f})")

    frozen = predict_prob(backbone, z0, boxes, height, width)
    norm0 = z0.norm(dim=1, keepdim=True)
    print("[step 7] arm, trainable parameters, max |P - P_frozen|, mask IoU with frozen")
    for path in sorted(glob.glob(str(CONFIGS / "arms" / "*.yaml"))):
        cfg = load_config(path)
        variable = build_variable(cfg, z0, init_seed=0)
        with torch.no_grad():
            z_tilde = variable()[0]
            decoded = norm0 * F.normalize(z_tilde, dim=1) if cfg["magnitude_preservation"] else z_tilde
            prob = predict_prob(backbone, decoded, boxes, height, width)
        a, b = prob > 0.5, frozen > 0.5
        iou = float((a & b).sum() / (a | b).sum())
        params = sum(p.numel() for p in variable.parameters() if p.requires_grad)
        print(f"  {cfg['arm']:>4}  {params:>9,}  {(prob - frozen).abs().max().item():.2e}  {iou:.4f}")

    if args.repro:
        stored = pd.read_csv(args.e12)
        stored = stored[(stored["prompt"] == "pp") & (stored["seed"] == 0)].set_index("image")
        cfg = load_config("E1")
        print(f"[step 1] E1 vs stored CEB-MedSAM (E12 CBES), pp, seed 0")
        for count, (_, name, image, targets, box_fn) in enumerate(get_samples("bkai"), start=1):
            if count > args.repro:
                break
            gt = targets["polyp"]
            height, width = image.shape[:2]
            x = backbone.preprocess(image)
            z0 = backbone.encode(x)
            z_view = backbone.encode(augmented_view(x, torch.Generator().manual_seed(stable_seed(0, name, "mild"))))
            boxes = [backbone.box_transform(b, height, width) for b in box_fn(gt)]
            rs = stable_seed(0, name, "mild", "CBES", "polyp", "pp")
            result = adapt(backbone, z0, z_view, boxes, cfg, np.random.default_rng(rs),
                           torch.Generator(device=z0.device).manual_seed(rs), height, width)
            dice = all_metrics(result["prob"].cpu().numpy(), gt)["dice"]
            row = stored.loc[name]
            print(f"  {name}: Dice {dice:.3f} (stored {row['dice']:.3f}), stop {result['stop_step']} (stored {row['stop_step']})")


if __name__ == "__main__":
    main()
