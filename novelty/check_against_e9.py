"""Check: this code with `mamba_original` gives the stored E9 test rows (2 images, 5 prompts, seed 0)."""
import io
import subprocess

import pandas as pd
from common import CFG, HERE, PROMPTS, adapt, build_backbone, cases

text = subprocess.run(["git", "show", "E9(Multidirectional-Mamba):results/E9/results.csv"], cwd=HERE, capture_output=True, text=True, check=True).stdout
stored = pd.read_csv(io.StringIO(text)).set_index(["image", "prompt", "seed"])
backbone = build_backbone("medsam", "cuda")
worst = 0.0
for case in cases(backbone, "test", PROMPTS, [0], limit=2):
    out = adapt(backbone, case, 0, "mamba_original", 2e-3)
    row = stored.loc[(case["image"], case["prompt"], 0)]
    worst = max(worst, abs(out["final"]["dice"] - row["dice"]))
    assert out["step"] == row["stop_step"], (case["image"], case["prompt"], out["step"], row["stop_step"])
print(f"stop steps equal; largest Dice difference {worst:.2e}")
