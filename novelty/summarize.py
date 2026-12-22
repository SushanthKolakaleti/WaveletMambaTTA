"""Means per refiner and prompt, and paired differences with a 95% bootstrap CI over images."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).with_name("results")
d = pd.concat([pd.read_csv(f) for f in sorted(R.glob("test_*.csv"))])
item = d.groupby(["refiner", "image", "prompt"], as_index=False)[["dice", "fn_pct", "fp_pct"]].mean()
table = item.pivot_table(index="refiner", columns="prompt", values="dice")
table["mean"] = table.mean(axis=1)
table[["fn_pct", "fp_pct"]] = item.groupby("refiner")[["fn_pct", "fp_pct"]].mean()
print(table.round(2).sort_values("mean").to_string())
table.to_csv(R / "summary.csv")
image = item.groupby(["refiner", "image"]).dice.mean().unstack("refiner")
seeds = d.groupby(["refiner", "seed"]).dice.mean().unstack("seed")
print(seeds.round(2).to_string())
rng, rows = np.random.default_rng(0), []
for a, b in [("mamba", "mamba_local"), ("mamba", "mamba_shuffled"), ("mamba_shuffled", "mamba_local"), ("cnn", "mamba_local"), ("mamba", "cnn"),
             ("mamba", "linear"), ("mamba_local", "linear"), ("mamba_local", "frozen"), ("mamba", "frozen")]:
    g = (image[a] - image[b]).to_numpy()
    low, high = np.percentile(g[rng.integers(0, len(g), (10000, len(g)))].mean(1), [2.5, 97.5])
    s = (seeds.loc[a] - seeds.loc[b if b != "frozen" else a]).round(2).tolist() if b != "frozen" else ""
    rows.append({"a": a, "b": b, "a_minus_b": g.mean(), "ci_low": low, "ci_high": high, "images_a_better_pct": 100 * (g > 0).mean(), "per_seed": s})
rows = pd.DataFrame(rows)
print(rows.round(2).to_string(index=False))
rows.to_csv(R / "differences.csv", index=False)
