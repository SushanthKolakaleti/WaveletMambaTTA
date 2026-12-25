"""Pick each combination's weight on the tuning data (rule fixed before the run: highest mean Dice of pp, lp0.2, sp0.2).
Also name the best combination; the refiner stage uses it."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).with_name("results")
d = pd.concat([pd.read_csv(f) for f in sorted(R.glob("tune_*_*.csv"))])
table = d.groupby(["arm", "weight", "prompt"]).dice.mean().unstack("prompt")
table["mean"] = table.mean(axis=1)
table["stop_step"] = d.groupby(["arm", "weight"]).step.mean()
print(table.round(2).to_string())
table.to_csv(R / "tuning_summary.csv")
best = {}
for arm, group in table.groupby(level="arm"):
    row = group["mean"].idxmax()
    best[arm] = float(group["mean"].max())
    json.dump({"weight": float(row[1])}, open(R / f"best_{arm}.json", "w"))
    print(arm, "weight", row[1], "mean", round(best[arm], 2))
choice = max(best, key=best.get)
(R / "best_combination.txt").write_text(choice)
print("best combination:", choice)
