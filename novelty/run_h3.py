"""H3: under equal conditions, does Mamba's scan beat refiners without a spatial scan?

Same start (zero correction), same LayerNorm, matched weights, same losses, same learning-rate sweep.
    python run_h3.py <refiner>        refiner: linear | mamba | mamba_shuffled | mamba_local

1. Sweep the learning rate on the first 50 training images (pp, lp0.2, sp0.2, seed 0).
2. Test on the 200 test images (5 prompts, 3 seeds) with the best rate and the adaptive stop.
3. Repeat the 50 training images with 100 fixed steps and no early stop.

Decision rule (fixed before the run), on the paired test Dice averaged over prompts and seeds, 95% bootstrap CI:
    mamba > linear          the Mamba refiner is better than a refiner without a scan
    mamba > mamba_local     exchange between positions helps (same weights, same start)
    mamba > mamba_shuffled  the true spatial order matters
H3 is supported only if all three intervals lie above 0.
"""
import csv
import json
import os
import sys

from common import PROMPTS, RESULTS, adapt, build_backbone, cases

name = sys.argv[1]
LIMIT = int(os.environ.get("LIMIT", 0))
RATES = [5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
TUNE = ("pp", "lp0.2", "sp0.2")
out = (RESULTS.parent / "smoke") if LIMIT else RESULTS
out.mkdir(exist_ok=True)
backbone = build_backbone("medsam", "cuda")


def write(file, rows):
    with open(out / file, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


rows, totals = [], {r: [] for r in RATES}
for case in cases(backbone, "train", TUNE, [0], limit=LIMIT or 50):
    for rate in RATES:
        r = adapt(backbone, case, 0, name, rate)
        totals[rate].append(r["final"]["dice"])
        rows.append({"refiner": name, "lr": rate, "image": case["image"], "prompt": case["prompt"], "stop_step": r["step"], **r["final"]})
write(f"tuning_{name}.csv", rows)
best = max(RATES, key=lambda r: sum(totals[r]))
json.dump({"lr": best}, open(out / f"best_{name}.json", "w"))
print("best lr", best, flush=True)

rows = []
for case in cases(backbone, "train", TUNE, [0], limit=LIMIT or 50):
    r = adapt(backbone, case, 0, name, best, stop=False, record=(3, 10, 25, 50, 100), t_max=100)
    rows += [{"refiner": name, "image": case["image"], "prompt": case["prompt"], "step": s, **v,
              "kl": r["losses"][s][0], "dcr": r["losses"][s][1]} for s, v in r["records"].items()]
write(f"fixed_{name}.csv", rows)
print("fixed steps done", flush=True)

rows = []
for k, case in enumerate(cases(backbone, "test", PROMPTS, [0, 1, 2], limit=LIMIT or None)):
    for seed in (0, 1, 2):
        r = adapt(backbone, case, seed, name, best)
        rows.append({"refiner": name, "image": case["image"], "prompt": case["prompt"], "seed": seed, "stop_step": r["step"], **r["final"]})
    if k % 100 == 99:
        write(f"test_{name}.csv", rows)
        print(k + 1, "cases", flush=True)
write(f"test_{name}.csv", rows)
print("done", flush=True)
