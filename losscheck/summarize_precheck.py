"""Pre-check summary (Experiments 1 and 2, gradient check). BKAI training images 0-99, 5 prompts.

Rates are pooled over pixels of all cases (each also given as a mean over cases):
    shared FP  = |FP0 ∩ FPk| / |FP0|      lower is better: the view does not repeat the frozen model's extra pixels
    shared FN  = |FN0 ∩ FNk| / |FN0|      lower is better: the view does not repeat the missed pixels
    TP kept    = |TP0 ∩ TPk| / |TP0|      higher is better: the view keeps the correct foreground
Decision rules (fixed before the results): a view family is informative if its shared FP or shared FN is below the
photometric family's and its TP kept is >= 95%. A consensus target is useful if its Dice beats frozen MedSAM (paired 95% CI > 0).
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).with_name("results")
load = lambda p: pd.concat([pd.read_csv(f) for f in sorted(R.glob(p))])
views, cons, grads = load("screen_views_*.csv"), load("screen_consensus_*.csv"), load("screen_gradients_*.csv")
print("images", cons.image.nunique(), "cases", len(cons))
rows = []
for (fam, prompt), g in pd.concat([views, views.assign(prompt="all")]).groupby(["family", "prompt"]):
    rows.append({"family": fam, "prompt": prompt, "shared_fp_pct": 100 * g.fp_shared.sum() / max(g.fp0.sum(), 1),
                 "shared_fn_pct": 100 * g.fn_shared.sum() / max(g.fn0.sum(), 1), "tp_kept_pct": 100 * g.tp_kept.sum() / max(g.tp0.sum(), 1),
                 "view_dice": g.dice.mean()})
views_table = pd.DataFrame(rows).set_index(["prompt", "family"]).sort_index()
print(views_table.round(2).to_string()); views_table.to_csv(R / "precheck_views.csv")
member = views.groupby(["family", "member"])[["fp0", "fp_shared", "fn0", "fn_shared", "tp0", "tp_kept"]].sum()
member = pd.DataFrame({"shared_fp_pct": 100 * member.fp_shared / member.fp0, "shared_fn_pct": 100 * member.fn_shared / member.fn0,
                       "tp_kept_pct": 100 * member.tp_kept / member.tp0, "view_dice": views.groupby(["family", "member"]).dice.mean()})
print(member.round(2).to_string()); member.to_csv(R / "precheck_members.csv")
cols = ["frozen", "A_consensus", "B_consensus", "D_consensus", "D_coverage_pct", "D_correct_pct", "D_fg_correct_pct"]
ct = pd.concat([cons, cons.assign(prompt="all")]).groupby("prompt")[cols].mean()
print(ct.round(2).to_string()); ct.to_csv(R / "precheck_consensus.csv")
rng, out = np.random.default_rng(0), []
for c in ("A_consensus", "B_consensus", "D_consensus"):
    g = (cons[c] - cons.frozen).to_numpy()
    lo, hi = np.percentile(g[rng.integers(0, len(g), (10000, len(g)))].mean(1), [2.5, 97.5])
    out.append({"target": c, "gain_over_frozen": g.mean(), "ci_low": lo, "ci_high": hi, "cases_better_pct": 100 * (g > 0).mean(), "cases_worse_pct": 100 * (g < 0).mean()})
out = pd.DataFrame(out); print(out.round(2).to_string(index=False)); out.to_csv(R / "precheck_consensus_gain.csv", index=False)
gc = [c for c in grads.columns if c.startswith("cos_")]
gt = pd.concat([grads, grads.assign(prompt="all")]).groupby("prompt")[gc].mean()
gt.loc["positive_pct"] = (100 * (grads[gc] > 0).mean())
print(gt.round(4).to_string()); gt.to_csv(R / "precheck_gradients.csv")
