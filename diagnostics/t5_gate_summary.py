"""Choose tau on training images 0-99, then apply the pre-check rule to V4 on training images 100-199."""
import json

import numpy as np
import pandas as pd

from common import RESULTS

PROMPTS = ["pp", "lp0.1", "lp0.2", "sp0.1", "sp0.2"]
d = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("t5gate_*.csv"))])
d["v4_off"] = d.frozen_dice


def v4(frame, tau):
    return np.where(frame.occupancy > tau, frame.v1_dice, frame.frozen_dice)


select, hold = d[d["index"] < 100].copy(), d[d["index"] >= 100].copy()
taus = np.round(np.arange(0.05, 0.96, 0.05), 2)
grid = [(t, select.assign(v4=v4(select, t)).groupby("prompt").v4.mean()[PROMPTS].mean()) for t in taus]
tau = max(grid, key=lambda g: g[1])[0]
print("tau grid (mean Dice, images 0-99):", [(t, round(m, 2)) for t, m in grid])
print("chosen tau:", tau)

hold["v4"] = v4(hold, tau)
rng = np.random.default_rng(0)
rows = []
for p in PROMPTS:
    g = hold[hold.prompt == p]
    x = (g.v4 - g.frozen_dice).values
    boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    rows.append({"prompt": p, "frozen": g.frozen_dice.mean(), "v4": g.v4.mean(), "gain": x.mean(),
                 "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                 "gate_on": (g.occupancy > tau).mean() * 100, "v1": g.v1_dice.mean()})
table = pd.DataFrame(rows).set_index("prompt")
print(table.round(2))
ok_a = all(table.loc[p, "ci_low"] > 0 for p in ("sp0.1", "sp0.2"))
ok_b = all(table.loc[p, "gain"] >= -0.5 for p in ("pp", "lp0.1", "lp0.2"))
print("rule (a):", ok_a, " rule (b):", ok_b, " pass:", ok_a and ok_b)
table.round(3).to_csv(RESULTS / "t5gate_holdout.csv")
pd.DataFrame(grid, columns=["tau", "mean_dice_0_99"]).round(3).to_csv(RESULTS / "t5gate_tau.csv", index=False)
json.dump({"tau": float(tau), "pass": bool(ok_a and ok_b)}, open(RESULTS / "t5gate_choice.json", "w"))
