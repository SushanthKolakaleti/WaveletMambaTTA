"""Summarize one or more runs against a matching baseline run.

    python experiments/summarize.py outputs/E1_medsam_bkai --baseline outputs/E0_medsam_bkai

Per (prompt, structure): the mean over seeds per image, then the mean over images.
Gain = arm Dice - baseline Dice, in Dice points, paired image by image.
95% CI: paired bootstrap of the mean gain (10,000 resamples). p: Wilcoxon signed-rank test.
The table is printed and saved as summary_vs_<baseline arm>.csv (or summary.csv) in each run folder.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

KEYS = ["image", "structure", "prompt"]
METRICS = ["dice", "iou", "asd", "hd95", "ece", "brier", "fn_pct", "fp_pct", "dz_cos", "d_LL", "d_LH", "d_HL",
           "d_HH", "stop_step", "seconds", "peak_mem_mb", "trainable_params"]


def per_item(folder):
    frame = pd.read_csv(Path(folder) / "results.csv")
    metrics = [m for m in METRICS if m in frame.columns]
    return frame.groupby(KEYS, as_index=False)[metrics].mean(), frame["arm"].iloc[0]


def bootstrap_ci(values, resamples=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def summarize(folder, baseline, baseline_arm=None):
    items, arm = per_item(folder)
    metrics = [m for m in METRICS if m in items.columns]
    rows = []
    for (prompt, structure), group in items.groupby(["prompt", "structure"]):
        row = {"arm": arm, "prompt": prompt, "structure": structure, "n": len(group)}
        row |= {m: group[m].mean() for m in metrics}
        if baseline is not None:
            paired = group.merge(baseline, on=KEYS, suffixes=("", "_base"))
            gain = (paired["dice"] - paired["dice_base"]).to_numpy()
            low, high = bootstrap_ci(gain)
            row |= {"baseline": baseline_arm, "base_dice": paired["dice_base"].mean(), "gain": gain.mean(), "ci_low": low, "ci_high": high,
                    "p": wilcoxon(gain).pvalue if np.any(gain != 0) else 1.0}
        rows.append(row)
    table = pd.DataFrame(rows)
    name = f"summary_vs_{baseline_arm}.csv" if baseline is not None else "summary.csv"
    table.to_csv(Path(folder) / name, index=False)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--baseline", default=None)
    args = parser.parse_args()
    baseline, baseline_arm = per_item(args.baseline) if args.baseline else (None, None)
    pd.set_option("display.width", 200)
    for folder in args.runs:
        print(f"\n## {folder}\n")
        print(summarize(folder, baseline, baseline_arm).to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
