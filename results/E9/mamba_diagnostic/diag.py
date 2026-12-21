"""Why does the Mamba refiner (E9) not raise Dice? 100 fixed steps, no early stop, BKAI training split.

Usage (from the project root), one process per shard:
    python results/E9/mamba_diagnostic/diag.py <images> <prompt> <out.csv> <shard> <number of shards>
Then join the shard CSV files into results.csv and run agg.py. See README.md in this folder.
"""
import sys, csv, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np, torch, torch.nn.functional as F
from wmtta.adaptation.engine import build_variable, _wavelet_reference, predict_prob, embedding_change
from wmtta.adaptation.views import augmented_view
from wmtta.backbones import build_backbone
from wmtta.datasets import get_samples
from wmtta.datasets.prompts import perturb_box
from wmtta.losses.foreground_entropy import entropy_loss
from wmtta.losses.wavelet_contrastive import dcr
from wmtta.losses.wavelet_kl import vmf_kl
from wmtta.modules.wavelet import SUBBANDS, dwt_haar, flat_positions
from wmtta.utils import load_config, stable_seed
N, PROMPT, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3]
cfgs = {"Z": load_config("E9", {"variable": "spatial", "lr": 5e-3}),
        "linear": load_config("E9", {"refiner": {"type": "linear"}, "lr": 5e-3}),
        "mamba": load_config("E9", {"lr": 2e-3}),
        "mamba_ln": load_config("E9", {"lr": 2e-3}),
        "lowrank": load_config("E9", {"refiner": {"type": "lowrank"}, "lr": 5e-3})}
SHARD, K = int(sys.argv[4]), int(sys.argv[5])
bb = build_backbone("medsam", "cuda")
def dice(p, gt):
    m = p.cpu().numpy() > .5; return 200*(m & gt).sum()/(m.sum()+gt.sum())
def shared_fraction(d):            # d [1,C,H,W]: energy of the position-mean / total energy
    f = flat_positions(d); return float(f.shape[0]*f.mean(0).pow(2).sum()/f.pow(2).sum().clamp_min(1e-20))
rows = []; t0 = time.time()
for n, (_, name, image, targets, box_fn) in enumerate(get_samples("bkai", "train")):
    if n >= N: break
    if n % K != SHARD: continue
    H, W = image.shape[:2]; x = bb.preprocess(image); z0 = bb.encode(x)
    zv = bb.encode(augmented_view(x, torch.Generator().manual_seed(stable_seed(0, name, "mild"))))
    norm0 = z0.norm(dim=1, keepdim=True); dec = lambda z: norm0*F.normalize(z, dim=1)
    for st, gt in targets.items():
        gt = gt.astype(bool)
        if not gt.any() or not box_fn(gt): continue
        boxes = [bb.box_transform(perturb_box(b, PROMPT, W, H, np.random.default_rng(stable_seed(name, st, PROMPT, k))), H, W) for k, b in enumerate(box_fn(gt))]
        G = torch.from_numpy(gt).cuda().float()
        base = dice(predict_prob(bb, z0, boxes, H, W), gt); deltas = {}
        for mode in ("self", "oracle"):
            for v, cfg in cfgs.items():
                if mode == 'oracle' and v not in ('Z', 'mamba'): continue
                ref = _wavelet_reference(cfg, z0, zv)
                var = build_variable(cfg, z0, stable_seed(0, name, st, PROMPT, "phi"))
                if v == 'mamba_ln': var.refiner.out_proj.register_forward_pre_hook(lambda m, i: (F.layer_norm(i[0], i[0].shape[-1:]),))
                rs = stable_seed(0, name, "mild", "CBES", st, PROMPT)
                rng, gen = np.random.default_rng(rs), torch.Generator(device="cuda").manual_seed(rs)
                opt = torch.optim.Adam([p for p in var.parameters() if p.requires_grad], lr=cfg["lr"])
                r = dict(image=name, mode=mode, var=v, base=base)
                if v not in ("Z", "lowrank") and mode == "self":
                    with torch.no_grad():
                        hh = []; hk = var.refiner.out_proj.register_forward_pre_hook(lambda m, i: hh.append(i[0])); var(); hk.remove()
                        h = hh[0].reshape(-1, hh[0].shape[-1]); hn = F.normalize(h, dim=1)
                        r["h_cos"] = float((hn@hn.t()).mean()); r["h_norm"] = float(h.norm(dim=1).mean())
                        e = torch.linalg.svdvals(h)**2; q = e/e.sum(); r["h_effrank"] = float(torch.exp(-(q*q.clamp_min(1e-20).log()).sum()))
                for step in range(1, 101):
                    zt, bands = var()
                    if mode == "self":
                        bands = bands if bands is not None else dwt_haar(zt); kl = dc = 0.
                        for k, s in enumerate(SUBBANDS):
                            mu = F.normalize(flat_positions(bands[k]), dim=1)[ref[s]["valid"]]
                            kl = kl + .25*vmf_kl(mu, ref[s]["mu_b"], cfg["kappa_e"], cfg["kappa_b"], None)
                            dc = dc + .25*dcr(mu, ref[s]["mu_b"], cfg["kappa_e"], cfg["kappa_b"], rng, gen, None)
                        loss = kl + dc + cfg["lambda_em"]*sum(entropy_loss(bb.decode_logits(dec(zt), b), cfg["alpha"], cfg["em_mode"]) for b in boxes)
                        if step in (1, 100): r[f"kl{step}"], r[f"dcr{step}"] = kl.item(), dc.item()
                    else:
                        p = torch.stack([bb.native_prob(bb.decode_logits(dec(zt), b), H, W)[0] for b in boxes]).amax(0).clamp(1e-6, 1-1e-6)
                        loss = F.binary_cross_entropy(p, G) + 1 - 2*(p*G).sum()/(p.sum()+G.sum())
                    opt.zero_grad(); loss.backward(); opt.step()
                    if step in (3, 10, 100):
                        with torch.no_grad():
                            z = dec(var()[0]); r[f"dice{step}"] = dice(predict_prob(bb, z, boxes, H, W), gt)
                            r[f"dz{step}"] = embedding_change(z, z0)["dz_cos"]; r[f"shared{step}"] = shared_fraction(z-z0)
                with torch.no_grad():
                    d = z - z0; deltas[mode, v] = d; m = d.mean((2, 3), keepdim=True)
                    r["dice_shared_only"] = dice(predict_prob(bb, dec(z0+m), boxes, H, W), gt)
                    r["dice_local_only"] = dice(predict_prob(bb, dec(z0+d-m), boxes, H, W), gt)
                    r["cos_to_Z"] = float(F.cosine_similarity(d.flatten(), deltas[mode, "Z"].flatten(), dim=0))
                rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(n+1, f"{time.time()-t0:.0f}s", flush=True)
