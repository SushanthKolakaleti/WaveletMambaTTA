"""Shared parts of the loss-candidate check. The project code in wmtta/ is used unchanged.

The variable is the embedding Z itself (as E1), unless a refiner is named. Candidate signals:
    A  prompt consistency    consensus of the frozen masks from 9 boxes around the given box
    B  geometric consistency consensus of the frozen masks from 5 views (identity, 2 flips, both flips,
                             zoom-out), each mapped back to the original image
    C  image evidence        L_image = sum_(i,j) w_ij (p_i - p_j)^2 / |E|, w_ij from colour and distance
    D  pseudo-labels         pixels where the mean of the A and B masks is >= 0.9 (label 1) or <= 0.1 (label 0)
Every target is fixed before the first step. Masks are compared on the decoder's 256 x 256 grid.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wmtta.adaptation.adaptive_stopping import AdaptiveStopping  # noqa: E402
from wmtta.adaptation.engine import predict_prob  # noqa: E402
from wmtta.adaptation.views import augmented_view  # noqa: E402
from wmtta.backbones import build_backbone  # noqa: E402,F401
from wmtta.datasets import get_samples  # noqa: E402
from wmtta.datasets.prompts import perturb_box  # noqa: E402
from wmtta.losses.foreground_entropy import entropy_loss  # noqa: E402
from wmtta.losses.wavelet_contrastive import dcr  # noqa: E402
from wmtta.losses.wavelet_kl import vmf_kl  # noqa: E402
from wmtta.modules.mamba_refiner import ResidualSubbandRefiner  # noqa: E402
from wmtta.modules.wavelet import dwt_haar, flat_positions, idwt_haar  # noqa: E402
from wmtta.utils import load_config, stable_seed  # noqa: E402

RESULTS = HERE / "results"
PROMPTS = ("pp", "lp0.1", "lp0.2", "sp0.1", "sp0.2")
CFG = load_config("E1")  # CEB-MedSAM: kappa, beta, lambda_em, alpha, stop rule
GRID = 256
# A: (all four sides out by s x box size) for s in -0.1, -0.05, 0, 0.05, 0.1, and shifts by 0.05 x box size.
BOX_CHANGES = [("scale", s) for s in (-0.1, -0.05, 0.0, 0.05, 0.1)] + [("shift", d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
VIEWS = ("identity", "hflip", "vflip", "hvflip", "zoom_out")
ZOOM = 1.25
SIGMA_COLOUR, SIGMA_SPACE = 0.1, 2.0  # C: RGB in [0, 1]; distance in grid cells. Set by hand, not tuned.
OFFSETS = [(dy * d, dx * d) for d in (1, 2, 4) for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))]
THRESHOLD = 0.9


# ---------------------------------------------------------------- boxes and views

def change_box(box, change, width, height):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    kind, value = change
    if kind == "scale":
        x0, y0, x1, y1 = x0 - value * w, y0 - value * h, x1 + value * w, y1 + value * h
    else:
        x0, x1, y0, y1 = x0 + 0.05 * value[0] * w, x1 + 0.05 * value[0] * w, y0 + 0.05 * value[1] * h, y1 + 0.05 * value[1] * h
    x0, x1 = np.clip([x0, x1], 0, width - 1)
    y0, y1 = np.clip([y0, y1], 0, height - 1)
    return (float(x0), float(y0), float(max(x1, x0 + 1)), float(max(y1, y0 + 1)))


def transform(view, image, boxes):
    """Give the transformed image, its boxes (pixels) and the inverse map for a probability map."""
    height, width = image.shape[:2]
    if view == "zoom_out":
        big_h, big_w = round(ZOOM * height), round(ZOOM * width)
        oy, ox = (big_h - height) // 2, (big_w - width) // 2
        canvas = np.zeros((big_h, big_w, 3), dtype=image.dtype)
        canvas[oy:oy + height, ox:ox + width] = image
        return canvas, [(x0 + ox, y0 + oy, x1 + ox, y1 + oy) for x0, y0, x1, y1 in boxes], lambda p: p[oy:oy + height, ox:ox + width]
    flip_x, flip_y = view in ("hflip", "hvflip"), view in ("vflip", "hvflip")
    out = image[:, ::-1] if flip_x else image
    out = out[::-1] if flip_y else out
    new = []
    for x0, y0, x1, y1 in boxes:
        if flip_x:
            x0, x1 = width - 1 - x1, width - 1 - x0
        if flip_y:
            y0, y1 = height - 1 - y1, height - 1 - y0
        new.append((x0, y0, x1, y1))

    def inverse(p):
        p = p.flip(1) if flip_x else p
        return p.flip(0) if flip_y else p
    return np.ascontiguousarray(out), new, inverse


def to_grid(prob):
    """Native probability [H, W] -> decoder grid [256, 256] (the decoder grid covers the whole image)."""
    return F.interpolate(prob[None, None].float(), (GRID, GRID), mode="area")[0, 0]


# ---------------------------------------------------------------- cases

def cases(backbone, split, prompts, seeds, limit=None, shard=0, shards=1, geometric=True):
    """One dict per image and prompt. Boxes, views and seeds as in experiments/run.py, plus the candidate targets."""
    for n, (_, name, image, targets, box_fn) in enumerate(get_samples("bkai", split)):
        if limit is not None and n >= limit:
            break
        if n % shards != shard:
            continue
        height, width = image.shape[:2]
        x = backbone.preprocess(image)
        z0 = backbone.encode(x)
        views = {s: backbone.encode(augmented_view(x, torch.Generator().manual_seed(stable_seed(s, name, "mild")))) for s in seeds}
        small = F.interpolate(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().cuda() / 255.0, (GRID, GRID), mode="area")[0]
        weights = pair_weights(small)
        geo = {}
        if geometric:
            for view in VIEWS[1:]:
                img, _, inverse = transform(view, image, [])
                geo[view] = (backbone.encode(backbone.preprocess(img)), img.shape[:2], inverse)
        for structure, gt in targets.items():
            if not gt.any() or not box_fn(gt):
                continue
            for prompt in prompts:
                pixel_boxes = [perturb_box(b, prompt, width, height, np.random.default_rng(stable_seed(name, structure, prompt, k)))
                               for k, b in enumerate(box_fn(gt))]
                case = {"image": name, "structure": structure, "prompt": prompt, "gt": gt.astype(bool), "z0": z0, "views": views,
                        "boxes": [backbone.box_transform(b, height, width) for b in pixel_boxes], "h": height, "w": width,
                        "weights": weights}
                case.update(candidate_masks(backbone, case, image, pixel_boxes, geo))
                yield case


@torch.no_grad()
def candidate_masks(backbone, case, image, pixel_boxes, geo):
    """Frozen masks (native size) for the A boxes and the B views, and the fixed targets on the 256 grid."""
    height, width = case["h"], case["w"]
    a = []
    for change in BOX_CHANGES:
        boxes = [backbone.box_transform(change_box(b, change, width, height), height, width) for b in pixel_boxes]
        a.append(predict_prob(backbone, case["z0"], boxes, height, width))
    out = {"masks_A": a, "prob0": a[2]}  # a[2] = scale 0 = the given box
    if geo:
        b = [a[2]]
        for view, (z, size, inverse) in geo.items():
            _, moved, _ = transform(view, image, pixel_boxes)
            boxes = [backbone.box_transform(m, *size) for m in moved]
            b.append(inverse(predict_prob(backbone, z, boxes, *size)))
        out["masks_B"] = b
        q = torch.stack(a + b[1:]).mean(0)
        out["target_D"] = to_grid(q)
        out["target_B"] = to_grid(torch.stack(b).mean(0))
    out["target_A"] = to_grid(torch.stack(a).mean(0))
    return out


# ---------------------------------------------------------------- losses

def pair_weights(small):
    """w_ij = exp(-||I_i - I_j||^2 / (2 sigma_c^2) - ||r_i - r_j||^2 / (2 sigma_s^2)) for each offset; small: [3, 256, 256]."""
    out = []
    for dy, dx in OFFSETS:
        a, b = shifted(small, dy, dx)
        colour = (a - b).pow(2).sum(0)
        out.append(torch.exp(-colour / (2 * SIGMA_COLOUR ** 2) - (dy * dy + dx * dx) / (2 * SIGMA_SPACE ** 2)))
    return out


def shifted(t, dy, dx):
    """The pairs (i, i + (dy, dx)) that lie inside the grid: two aligned views of the last two dims."""
    h, w = t.shape[-2:]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    return t[..., ys, xs], t[..., yd, xd]


def image_loss(prob, weights):
    """L_image = sum over pairs of w_ij (p_i - p_j)^2, divided by the number of pairs."""
    total = count = 0.0
    for (dy, dx), w in zip(OFFSETS, weights):
        a, b = shifted(prob, dy, dx)
        total = total + (w * (a - b).pow(2)).sum()
        count += a.numel()
    return total / count


def soft_bce(prob, target):
    return F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), target)


def pseudo_loss(prob, q):
    keep = (q >= THRESHOLD) | (q <= 1 - THRESHOLD)
    if not keep.any():
        return prob.sum() * 0.0
    return F.binary_cross_entropy(prob[keep].clamp(1e-6, 1 - 1e-6), (q[keep] >= THRESHOLD).float())


def gt_loss(prob, gt_grid):
    """Supervised BCE + Dice on the 256 grid. Diagnostic only."""
    prob = prob.clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(prob, gt_grid) + 1 - 2 * (prob * gt_grid).sum() / (prob.sum() + gt_grid.sum())


def ceb_loss(z, case, seed, rng, generator, decoded, backbone):
    """CEB-MedSAM (E1): beta L_KL + L_DCR over the 64 x 64 positions + lambda L_EM. Same call order as the engine."""
    mu_e = F.normalize(flat_positions(z), dim=1)
    mu_b = F.normalize(flat_positions(case["views"][seed]), dim=1)
    loss = CFG["beta"] * vmf_kl(mu_e, mu_b, CFG["kappa_e"], CFG["kappa_b"])
    loss = loss + dcr(mu_e, mu_b, CFG["kappa_e"], CFG["kappa_b"], rng, generator)
    return loss + CFG["lambda_em"] * sum(entropy_loss(backbone.decode_logits(decoded, b), CFG["alpha"], CFG["em_mode"]) for b in case["boxes"])


def grid_prob(backbone, z, boxes):
    """Union over boxes of the decoder probability on the 256 grid."""
    return torch.stack([torch.sigmoid(backbone.decode_logits(z, b))[0, 0] for b in boxes]).amax(0)


def candidate_loss(name, prob, case):
    if name == "A":
        return soft_bce(prob, case["target_A"])
    if name == "B":
        return soft_bce(prob, case["target_B"])
    if name == "C":
        return image_loss(prob, case["weights"])
    if name == "D":
        return pseudo_loss(prob, case["target_D"])
    raise ValueError(name)


# ---------------------------------------------------------------- variable and loop

class Refiner(ResidualSubbandRefiner):
    """Residual subband refiner with LayerNorm on the mixer output (as in the H3 check)."""

    def __init__(self, name):
        super().__init__(256, "mamba" if name == "mamba" else "linear", hidden_dim=36 if name == "linear" else 32)

    def forward(self, bands):
        context = self.mixer(self.in_proj(torch.cat(bands, dim=1).permute(0, 2, 3, 1)))
        residual = self.out_proj(F.layer_norm(context, context.shape[-1:])).permute(0, 3, 1, 2)
        return [band + r for band, r in zip(bands, residual.chunk(4, dim=1))]


class Variable(nn.Module):
    def __init__(self, z0, refiner=None, seed=0):
        super().__init__()
        if refiner is None:
            self.z = nn.Parameter(z0.clone())
        else:
            self.bands0 = [b.detach() for b in dwt_haar(z0)]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.refiner = Refiner(refiner).to(z0.device)

    def forward(self):
        return self.z if hasattr(self, "z") else idwt_haar(self.refiner(self.bands0))


def keep_norm(z, z0):
    return z0.norm(dim=1, keepdim=True) * F.normalize(z, dim=1)


def scores(prob, gt):
    mask = prob.detach().cpu().numpy() > 0.5
    size = max(int(gt.sum()), 1)
    return {"dice": 200.0 * float((mask & gt).sum()) / max(int(mask.sum() + gt.sum()), 1),
            "fn_pct": 100.0 * float((~mask & gt).sum()) / size, "fp_pct": 100.0 * float((mask & ~gt).sum()) / size}


def adapt(backbone, case, seed, ceb=True, candidate=None, weight=1.0, lr=2e-3, refiner=None, t_max=100):
    """L = [CEB] + weight * [candidate]. Adaptive stop of the project. Give the final scores and the stop step."""
    z0, boxes = case["z0"], case["boxes"]
    key = (case["structure"], case["prompt"])
    variable = Variable(z0, refiner, stable_seed(seed, case["image"], *key, "phi"))
    noise = stable_seed(seed, case["image"], "mild", "CBES", *key)
    rng, generator = np.random.default_rng(noise), torch.Generator(device=z0.device).manual_seed(noise)
    optimizer = torch.optim.Adam(variable.parameters(), lr=lr)
    stopper = AdaptiveStopping(CFG["stopping"]["theta"], CFG["stopping"]["run"], True)
    previous = predict_prob(backbone, z0, boxes, case["h"], case["w"]) > 0.5
    for step in range(1, t_max + 1):
        z = variable()
        decoded = keep_norm(z, z0)
        loss = ceb_loss(z, case, seed, rng, generator, decoded, backbone) if ceb else 0.0
        if candidate:
            loss = loss + weight * candidate_loss(candidate, grid_prob(backbone, decoded, boxes), case)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            prob = predict_prob(backbone, keep_norm(variable(), z0), boxes, case["h"], case["w"])
        current = prob > 0.5
        stop = stopper.update(current, previous)
        previous = current
        if stop:
            break
    return {"step": step, **scores(prob, case["gt"])}
