"""H3 summary: test Dice per refiner and prompt, paired differences with 95% bootstrap CI, tuning and fixed steps."""
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).with_name("results")
d = pd.concat([pd.read_csv(f) for f in sorted(R.glob("test_*.csv"))])
for arm, file in (("E0", "E0(Frozen-MedSAM):results/E0/results.csv"), ("E9", "E9(Multidirectional-Mamba):results/E9/results.csv")):
    s = pd.read_csv(io.StringIO(subprocess.run(["git", "show", file], cwd=R, capture_output=True, text=True, check=True).stdout))
    d = pd.concat([d, s.assign(refiner=arm)[["refiner", "image", "prompt", "seed", "stop_step", "dice", "fn_pct", "fp_pct"]]])
item = d.groupby(["refiner", "image", "prompt"], as_index=False)[["dice", "fn_pct", "fp_pct", "stop_step"]].mean()
t = item.pivot_table(index="refiner", columns="prompt", values="dice")
t["mean"] = t.mean(axis=1)
t[["fn_pct", "fp_pct", "stop_step"]] = item.groupby("refiner")[["fn_pct", "fp_pct", "stop_step"]].mean()
t["lr"] = [json.load(open(R / f"best_{r}.json"))["lr"] if (R / f"best_{r}.json").exists() else np.nan for r in t.index]
print(t.round(3).sort_values("mean").to_string()); t.to_csv(R / "summary.csv")
seeds = d[d.refiner != "E0"].groupby(["refiner", "seed"]).dice.mean().unstack()
print(seeds.round(2).to_string())
image = item.groupby(["refiner", "image"]).dice.mean().unstack("refiner")
rng, rows = np.random.default_rng(0), []
for a, b in [("mamba", "linear"), ("mamba", "mamba_local"), ("mamba", "mamba_shuffled"), ("mamba", "E9"), ("linear", "E9"), ("mamba", "E0"), ("linear", "E0"), ("mamba_local", "E0")]:
    g = (image[a] - image[b]).to_numpy()
    lo, hi = np.percentile(g[rng.integers(0, len(g), (10000, len(g)))].mean(1), [2.5, 97.5])
    rows.append({"a": a, "b": b, "a_minus_b": g.mean(), "ci_low": lo, "ci_high": hi, "images_a_better_pct": 100 * (g > 0).mean()})
rows = pd.DataFrame(rows); print(rows.round(2).to_string(index=False)); rows.to_csv(R / "differences.csv", index=False)
tu = pd.concat([pd.read_csv(f) for f in sorted(R.glob("tuning_*.csv"))]).pivot_table(index="refiner", columns="lr", values="dice")
print(tu.round(2).to_string()); tu.to_csv(R / "tuning_summary.csv")
fx = pd.concat([pd.read_csv(f) for f in sorted(R.glob("fixed_*.csv"))])
ft = fx.pivot_table(index="refiner", columns="step", values="dice")
ft[["kl_100", "dcr_100"]] = fx[fx.step == 100].groupby("refiner")[["kl", "dcr"]].mean()
print(ft.round(3).to_string()); ft.to_csv(R / "fixed_summary.csv")
