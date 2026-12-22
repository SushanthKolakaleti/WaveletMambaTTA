"""H2 summary: Dice by guidance, variable and step; paired differences; frozen-model measurements."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).with_name("results")
runs = pd.concat([pd.read_csv(f) for f in sorted(R.glob("runs_*.csv"))])
frozen = pd.concat([pd.read_csv(f) for f in sorted(R.glob("frozen_*.csv"))])
runs.to_csv(R / "runs.csv", index=False)
frozen.to_csv(R / "frozen.csv", index=False)
print("cases", len(frozen), "images", frozen.image.nunique())
t = runs.pivot_table(index=["variable", "guidance"], columns="step", values="dice")
t["base"] = runs.groupby(["variable", "guidance"]).base_dice.mean()
print(t.round(2).to_string()); t.to_csv(R / "summary_by_step.csv")
p = runs[runs.step == 100].pivot_table(index=["variable", "guidance"], columns="prompt", values="dice")
print(p.round(2).to_string()); p.to_csv(R / "summary_by_prompt.csv")
l = runs[(runs.step == 100) & (runs.guidance != "ground_truth")].groupby(["variable", "guidance"])[["kl_start", "kl", "dcr_start", "dcr"]].mean()
print(l.round(4).to_string())
w = runs[runs.step == 100].assign(case=lambda d: d.image + d.prompt).pivot_table(index="case", columns=["variable", "guidance"], values="dice")
rng, rows = np.random.default_rng(0), []
for v in ("mamba", "direct"):
    for a, b in [("corrected", "second_view"), ("second_view", "own"), ("ground_truth", "corrected")]:
        g = (w[(v, a)] - w[(v, b)]).to_numpy()
        lo, hi = np.percentile(g[rng.integers(0, len(g), (10000, len(g)))].mean(1), [2.5, 97.5])
        rows.append({"variable": v, "a": a, "b": b, "a_minus_b": g.mean(), "ci_low": lo, "ci_high": hi})
rows = pd.DataFrame(rows); print(rows.round(2).to_string(index=False)); rows.to_csv(R / "differences.csv", index=False)
f = frozen.groupby("prompt").agg(dice=("dice", "mean"), dice_second_view=("dice_second_view", "mean"), fn_px=("fn_px", "sum"),
                                  fn_shared_px=("fn_shared_px", "sum"), fp_px=("fp_px", "sum"), fp_shared_px=("fp_shared_px", "sum"),
                                  grad_cos=("grad_cos", "mean"), grad_cos_pos=("grad_cos", lambda x: 100 * (x > 0).mean()))
f["fn_shared_pct"] = 100 * f.fn_shared_px / f.fn_px; f["fp_shared_pct"] = 100 * f.fp_shared_px / f.fp_px
print(f.round(3).to_string()); f.to_csv(R / "frozen_summary.csv")
print("all: grad_cos", frozen.grad_cos.mean().round(4), "positive %", (100 * (frozen.grad_cos > 0).mean()).round(1),
      "FN shared %", round(100 * frozen.fn_shared_px.sum() / frozen.fn_px.sum(), 1), "FP shared %", round(100 * frozen.fp_shared_px.sum() / frozen.fp_px.sum(), 1))
