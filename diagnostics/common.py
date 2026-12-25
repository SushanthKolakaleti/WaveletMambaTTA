"""Shared code of the diagnostic tests T1-T5 (taken from the H1-H3 novelty checks). wmtta/ is used unchanged.

Refiners (all start at zero correction, all use LayerNorm without parameters on the mixer output):
    mamba           four-direction Mamba refiner of the project
    mamba_shuffled  same weights; positions are permuted before the scans and restored after them
    mamba_local     same weights; every position is its own sequence of length 1, so no exchange
    linear          position-wise linear refiner, hidden size 36 to match the parameter budget
    cnn             3 x 3 convolution refiner (local context only)
    mamba_original  the project refiner without LayerNorm (used only to check this code against stored results)
    direct          no refiner: the embedding Z itself is the variable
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
from wmtta.adaptation.engine import _wavelet_reference, predict_prob  # noqa: E402
from wmtta.adaptation.views import augmented_view  # noqa: E402
from wmtta.backbones import build_backbone  # noqa: E402
from wmtta.datasets import get_samples  # noqa: E402
from wmtta.datasets.prompts import perturb_box  # noqa: E402
from wmtta.losses.foreground_entropy import entropy_loss  # noqa: E402
from wmtta.losses.wavelet_contrastive import dcr  # noqa: E402
from wmtta.losses.wavelet_kl import vmf_kl  # noqa: E402
from wmtta.modules.mamba_refiner import ResidualSubbandRefiner, count_parameters  # noqa: E402,F401
from wmtta.modules.wavelet import SUBBANDS, dwt_haar, flat_positions, idwt_haar  # noqa: E402
from wmtta.utils import load_config, stable_seed  # noqa: E402

RESULTS = HERE / "results"
PROMPTS = ("pp", "lp0.1", "lp0.2", "sp0.1", "sp0.2")
CFG = load_config("E9")  # loss weights and stop rule of the project's Mamba refiner


class Refiner(ResidualSubbandRefiner):
    def __init__(self, name, channels=256, positions=1024):
        mixer = "mamba" if name.startswith("mamba") else name
        super().__init__(channels, mixer, hidden_dim=36 if name == "linear" else 32)
        self.name = name
        self.permutation = None
        if name == "mamba_shuffled":  # drawn after the weights, so the weights equal those of `mamba`
            self.permutation = torch.randperm(positions)

    def mix(self, q):  # [b, h, w, d]
        if self.name == "mamba_local":
            return self.mixer.mamba(q.reshape(-1, 1, q.shape[-1])).reshape(q.shape)
        if self.name == "mamba_shuffled":
            order = self.permutation.to(q.device)
            out = self.mixer(q.flatten(1, 2)[:, order].reshape(q.shape))
            return out.flatten(1, 2)[:, torch.argsort(order)].reshape(q.shape)
        return self.mixer(q)

    def forward(self, bands):
        context = self.mix(self.in_proj(torch.cat(bands, dim=1).permute(0, 2, 3, 1)))
        if self.name != "mamba_original":
            context = F.layer_norm(context, context.shape[-1:])
        residual = self.out_proj(context).permute(0, 3, 1, 2)
        return [band + r for band, r in zip(bands, residual.chunk(4, dim=1))]


def build(name, seed, device="cuda"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Refiner(name).to(device)


class Variable(nn.Module):
    """The quantity that is optimized for one image: a refiner's weights, or Z itself."""

    def __init__(self, name, z0, seed):
        super().__init__()
        self.bands0 = [b.detach() for b in dwt_haar(z0)]
        if name == "direct":
            self.z = nn.Parameter(z0.clone())
        else:
            self.refiner = build(name, seed, z0.device)

    def forward(self):
        if hasattr(self, "z"):
            return self.z, dwt_haar(self.z)
        bands = self.refiner(self.bands0)
        return idwt_haar(bands), bands


def keep_norm(z, z0):
    """Magnitude preservation: Z^_i = ||Z0_i|| Z_i / ||Z_i||."""
    return z0.norm(dim=1, keepdim=True) * F.normalize(z, dim=1)


def alignment_loss(bands, ref, rng, generator):
    """Label-free KL + DCR of the project, averaged over the four subbands. Give (KL, DCR)."""
    kl = contrast = 0.0
    for k, s in enumerate(SUBBANDS):
        mu = F.normalize(flat_positions(bands[k]), dim=1)[ref[s]["valid"]]
        kl = kl + CFG["subband_weights"][s] * vmf_kl(mu, ref[s]["mu_b"], CFG["kappa_e"], CFG["kappa_b"], None)
        contrast = contrast + CFG["subband_weights"][s] * dcr(mu, ref[s]["mu_b"], CFG["kappa_e"], CFG["kappa_b"], rng, generator, None)
    return kl, contrast


def mask_loss(prob, gt):
    """Supervised BCE + Dice loss. Diagnostic only: it uses the ground truth."""
    prob = prob.clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(prob, gt) + 1 - 2 * (prob * gt).sum() / (prob.sum() + gt.sum())


def soft_prob(backbone, z, boxes, height, width):
    return torch.stack([backbone.native_prob(backbone.decode_logits(z, b), height, width)[0] for b in boxes]).amax(0)


def scores(prob, gt):
    """Dice, FN% (missed foreground / |G|) and FP% (extra foreground / |G|)."""
    mask = prob.detach().cpu().numpy() > 0.5
    size = max(int(gt.sum()), 1)
    return {"dice": 200.0 * float((mask & gt).sum()) / max(int(mask.sum() + gt.sum()), 1),
            "fn_pct": 100.0 * float((~mask & gt).sum()) / size, "fp_pct": 100.0 * float((mask & ~gt).sum()) / size}


def cases(backbone, split, prompts, seeds, limit=None, start=0, shard=0, shards=1):
    """One dict per image and prompt. Boxes, views and seeds are the same as in experiments/run.py."""
    for n, (_, name, image, targets, box_fn) in enumerate(get_samples("bkai", split)):
        if n < start or n % shards != shard:
            continue
        if limit is not None and n >= limit:
            break
        height, width = image.shape[:2]
        x = backbone.preprocess(image)
        z0 = backbone.encode(x)
        views = {s: backbone.encode(augmented_view(x, torch.Generator().manual_seed(stable_seed(s, name, "mild")))) for s in seeds}
        for structure, gt in targets.items():
            if not gt.any() or not box_fn(gt):
                continue
            for prompt in prompts:
                native = [perturb_box(b, prompt, width, height, np.random.default_rng(stable_seed(name, structure, prompt, k)))
                          for k, b in enumerate(box_fn(gt))]
                boxes = [backbone.box_transform(b, height, width) for b in native]
                yield {"image": name, "structure": structure, "prompt": prompt, "gt": gt.astype(bool), "z0": z0,
                       "views": views, "boxes": boxes, "native_boxes": native, "h": height, "w": width, "index": n}


def adapt(backbone, case, seed, name, lr, target=None, supervised=False, t_max=100, stop=True, record=()):
    """Optimize one variable on one case.

    target: embedding that KL and DCR align to (default: the second view of `seed`).
    supervised: use mask_loss instead of the label-free loss.
    Give {"records": {step: scores}, "step", "z", "losses": {step: (KL, DCR)}}.
    """
    z0, boxes, height, width = case["z0"], case["boxes"], case["h"], case["w"]
    key = (case["structure"], case["prompt"])
    variable = Variable(name, z0, stable_seed(seed, case["image"], *key, "phi"))
    noise = stable_seed(seed, case["image"], "mild", "CBES", *key)
    rng, generator = np.random.default_rng(noise), torch.Generator(device=z0.device).manual_seed(noise)
    ref = None if supervised else _wavelet_reference(CFG, z0, case["views"][seed] if target is None else target)
    gt = torch.from_numpy(case["gt"]).to(z0.device).float() if supervised else None
    optimizer = torch.optim.Adam(variable.parameters(), lr=lr)
    stopper = AdaptiveStopping(CFG["stopping"]["theta"], CFG["stopping"]["run"], True)
    previous = predict_prob(backbone, z0, boxes, height, width) > 0.5 if stop else None
    records, losses = {}, {}
    for step in range(1, t_max + 1):
        z, bands = variable()
        decoded = keep_norm(z, z0)
        if supervised:
            loss = mask_loss(soft_prob(backbone, decoded, boxes, height, width), gt)
        else:
            kl, contrast = alignment_loss(bands, ref, rng, generator)
            loss = kl + contrast + CFG["lambda_em"] * sum(
                entropy_loss(backbone.decode_logits(decoded, b), CFG["alpha"], CFG["em_mode"]) for b in boxes)
            if step == 1 or step in record:
                losses[step] = (kl.item(), contrast.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if stop or step in record or step == t_max:
            with torch.no_grad():
                final = keep_norm(variable()[0], z0)
                prob = predict_prob(backbone, final, boxes, height, width)
            if step in record or step == t_max:
                records[step] = scores(prob, case["gt"])
            if stop:
                current = prob > 0.5
                ended = stopper.update(current, previous)
                previous = current
                if ended:
                    break
    return {"records": records, "step": step, "z": final, "losses": losses, "final": scores(prob, case["gt"])}


# ---------------------------------------------------------------- added for T1-T5

def parameter_groups(variable):
    """Gradient norm of each part of the variable: in_proj, mixer, out_proj (refiners) or z (direct)."""
    if hasattr(variable, "z"):
        return {"z": variable.z}
    r = variable.refiner
    return {"in_proj": list(r.in_proj.parameters()), "mixer": list(r.mixer.parameters()), "out_proj": list(r.out_proj.parameters())}


def grad_norms(variable):
    out = {}
    for k, params in parameter_groups(variable).items():
        params = params if isinstance(params, list) else [params]
        g = [p.grad.flatten() for p in params if p.grad is not None]
        out[f"g_{k}"] = float(torch.cat(g).norm()) if g else 0.0
    return out


def mixer_output(refiner, bands):
    """The context Y = mixer(W_in F) before (and after) the LayerNorm. [b, h, w, d]."""
    q = refiner.in_proj(torch.cat(bands, dim=1).permute(0, 2, 3, 1))
    y = refiner.mix(q)
    return q, y
