"""One test-time adaptation run for one image, structure, prompt and seed (Algorithm 1 of the deck).

1. Z^0 = E(x) and Z' = E(x') are given (computed once outside, no gradient).
2. U = DWT(Z^0), V = DWT(Z') when a wavelet variable or loss needs them.
3. Build the variable: none (E0), spatial Z (E1), wavelet U (E1w, E2-E4) or module phi (E5-E18).
4. Each step: Z~ (and U~) from the variable; CEB terms; decoded embedding
   Z^_i = ||Z^0_i|| Z~_i / ||Z~_i||; segmentation term; Adam step on the variable only;
   new mask; adaptive stopping.
5. Return the final probability map and the stop step. The variable is discarded.

Loss (the configuration switches each term on or off):
    L = beta L_KL + L_DCR                                   spatial CEB (CEB-MedSAM)
      + sum_s w_s [beta_s L_KL^s + L_DCR^s]                  wavelet CEB, optional reliability weights r_i^s
      + lambda L_EM   or   lambda_R L_RSEG                    segmentation term
"""
import torch
import torch.nn.functional as F

from ..losses.foreground_entropy import entropy_loss
from ..losses.reliability import subband_reliability, subband_validity
from ..losses.reliable_segmentation import reliable_sets, rseg_loss
from ..losses.wavelet_contrastive import dcr
from ..losses.wavelet_kl import vmf_kl
from ..modules.mamba_refiner import count_parameters
from ..modules.wavelet import SUBBANDS, dwt_haar, flat_positions
from .adaptive_stopping import AdaptiveStopping
from .direct_latent import FrozenEmbedding, SpatialDirect
from .mamba_latent import ModuleRefinement
from .wavelet_latent import WaveletDirect


def build_variable(cfg, z0, init_seed):
    kind = cfg["variable"]
    if kind == "none":
        return FrozenEmbedding(z0)
    if kind == "spatial":
        return SpatialDirect(z0)
    if kind == "wavelet":
        return WaveletDirect(dwt_haar(z0), cfg["refine_subbands"])
    if kind == "module":
        return ModuleRefinement(dwt_haar(z0), cfg, init_seed)
    raise ValueError(f"unknown variable {kind}")


@torch.no_grad()
def predict_prob(backbone, z, boxes, height, width):
    """Native-size foreground probability; several boxes of one structure are merged by max (mask = union)."""
    return torch.stack([backbone.native_prob(backbone.decode_logits(z, b), height, width)[0] for b in boxes]).amax(0)


def _wavelet_reference(cfg, z0, z_view):
    """Fixed backward directions mu_b^s, valid positions and reliability r^s of each subband."""
    ref = {}
    for k, (u, v) in enumerate(zip(dwt_haar(z0), dwt_haar(z_view))):
        u_flat, v_flat = flat_positions(u), flat_positions(v)
        valid = subband_validity(u_flat, v_flat, cfg["min_norm_ratio"])
        ref[SUBBANDS[k]] = {
            "valid": valid,
            "mu_b": F.normalize(v_flat, dim=1)[valid],
            "r": subband_reliability(u_flat, v_flat, valid, cfg["reliability_eps"])[valid],
        }
    return ref


@torch.no_grad()
def embedding_change(final, z0):
    """How far the decoded embedding moved from Z^0.

    dz_cos = mean_i (1 - cos(Z^_i, Z^0_i)) over the H x W positions;
    d_s    = ||W(Z^)^s - W(Z^0)^s||_F / ||W(Z^0)^s||_F for each subband s.
    """
    out = {"dz_cos": float((1 - F.cosine_similarity(final, z0, dim=1)).mean())}
    for s, b_final, b_0 in zip(SUBBANDS, dwt_haar(final), dwt_haar(z0)):
        out[f"d_{s}"] = float((b_final - b_0).norm() / b_0.norm().clamp_min(1e-12))
    return out


def adapt(backbone, z0, z_view, boxes, cfg, rng, generator, height, width, init_seed=0):
    """Give {"stop_step", "prob", "trainable_params", "change", "probs_at"}.

    probs_at: {step: probability map} for the steps in cfg["stopping"]["record_steps"] (fixed-step checks).
    """
    variable = build_variable(cfg, z0, init_seed)
    params = [p for p in variable.parameters() if p.requires_grad]
    if not params:
        return {"stop_step": 0, "prob": predict_prob(backbone, z0, boxes, height, width), "trainable_params": 0,
                "change": embedding_change(z0, z0), "probs_at": {}}

    kappa_e, kappa_b, beta = cfg["kappa_e"], cfg["kappa_b"], cfg["beta"]
    compression, contrastive, segmentation = cfg["compression"], cfg["contrastive"], cfg["segmentation"]
    norm0 = z0.norm(dim=1, keepdim=True)

    def decode(z_tilde):
        return norm0 * F.normalize(z_tilde, dim=1) if cfg["magnitude_preservation"] else z_tilde

    mu_b = F.normalize(flat_positions(z_view), dim=1)
    wavelet_ref = _wavelet_reference(cfg, z0, z_view) if "wavelet" in (compression, contrastive) else None
    seg_ref = None
    if segmentation == "reliable":
        if cfg["lambda_r"] is None:
            raise ValueError("lambda_r is not set: tune it before running the reliable segmentation loss")
        with torch.no_grad():
            seg_ref = [reliable_sets(backbone.decode_logits(z0, b), backbone.decode_logits(z_view, b), cfg["alpha"])
                       for b in boxes]

    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    stop_cfg = cfg["stopping"]
    stopper = AdaptiveStopping(stop_cfg["theta"], stop_cfg["run"], stop_cfg["adaptive"])
    record = set(stop_cfg.get("record_steps") or [])
    probs_at = {}
    prob = predict_prob(backbone, z0, boxes, height, width)
    previous = prob > 0.5
    step = 0
    for step in range(1, stop_cfg["t_max"] + 1):
        z_tilde, bands = variable()
        loss = 0.0
        if "spatial" in (compression, contrastive):
            mu_e = F.normalize(flat_positions(z_tilde), dim=1)
            if compression == "spatial":
                loss = loss + beta * vmf_kl(mu_e, mu_b, kappa_e, kappa_b)
            if contrastive == "spatial":
                loss = loss + dcr(mu_e, mu_b, kappa_e, kappa_b, rng, generator)
        if wavelet_ref is not None:
            bands = bands if bands is not None else dwt_haar(z_tilde)
            for k, s in enumerate(SUBBANDS):
                if s not in cfg["loss_subbands"]:
                    continue
                ref = wavelet_ref[s]
                mu_e_s = F.normalize(flat_positions(bands[k]), dim=1)[ref["valid"]]
                w_s = cfg["subband_weights"][s]
                if compression == "wavelet":
                    weights = ref["r"] if cfg["reliability_kl"] else None
                    loss = loss + w_s * cfg["beta_s"][s] * vmf_kl(mu_e_s, ref["mu_b"], kappa_e, kappa_b, weights)
                if contrastive == "wavelet":
                    weights = ref["r"] if cfg["reliability_dcr"] else None
                    loss = loss + w_s * dcr(mu_e_s, ref["mu_b"], kappa_e, kappa_b, rng, generator, weights)
        if segmentation == "entropy":
            decoded = decode(z_tilde)
            loss = loss + cfg["lambda_em"] * sum(
                entropy_loss(backbone.decode_logits(decoded, b), cfg["alpha"], cfg["em_mode"]) for b in boxes)
        elif segmentation == "reliable":
            decoded = decode(z_tilde)
            loss = loss + cfg["lambda_r"] * sum(
                rseg_loss(backbone.decode_logits(decoded, b), *sets) for b, sets in zip(boxes, seg_ref))
        if not torch.is_tensor(loss):
            raise ValueError("the configuration switches every loss term off")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            prob = predict_prob(backbone, decode(variable()[0]), boxes, height, width)
        if step in record:
            probs_at[step] = prob
        current = prob > 0.5
        stop = stopper.update(current, previous)
        previous = current
        if stop:
            break
    with torch.no_grad():
        final = decode(variable()[0])
    return {"stop_step": step, "prob": prob, "trainable_params": count_parameters(variable),
            "change": embedding_change(final, z0), "probs_at": probs_at}
