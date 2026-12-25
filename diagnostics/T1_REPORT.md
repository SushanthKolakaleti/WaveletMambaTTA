# T1: architecture compatibility of the refiner

**Updated:** 2026-12-25 10:23 IST
**Branch:** `T1(Mamba-architecture-compatibility)`. A diagnostic test, not a method arm.

## Why this test

The label-free losses gave the refiner no useful signal (H2, Option 2). Before a new loss is designed, this test
checks whether the refiner can carry a correction at all: does a signal reach every part of it, does its output
change the embedding, and can it make a correction that stays inside one image region?

## Setup

- Data: BKAI training images 0–49, prompt sp0.2 (each side of the box moves in by 20%), seed 0. 50 cases.
- No label-free loss. The ground truth is the signal (diagnostic only).
- Script: `t1_architecture.py`. Rows: `results/t1_*.csv`. Summary: `results/t1_summary.csv`.

| Arm ID | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| mamba_original | — | the E9 refiner, unchanged (no LayerNorm) | GT mask (Part B); synthetic correction (Part C) | φ (76,448) | B: 10; C: 300 | nothing |
| mamba | mamba_original | LayerNorm (no parameters) on the mixer output | same | φ (76,448) | same | nothing |
| linear | mamba | position-wise linear mixer, hidden 36 | same | φ (76,120) | same | nothing |
| cnn | mamba | 3 × 3 convolution mixer | same | φ (75,840) | same | nothing |
| direct | — | no refiner: Z itself | GT mask (Part B only) | Z (1,048,576) | 10 | nothing |

Legend: φ = refiner weights, reset per image; W_out = 0 at the start, so every refiner starts at the frozen mask.

Equations:
- Refiner: Q = W_in F, Y = mixer(Q), R^s = W_out^s Y (+ LayerNorm on Y for mamba, linear, cnn), Ũ^s = U^s + R^s.
- Part A: mean per-position norm ‖Y_i‖ at initialization.
- Part B: loss L = BCE(P, G) + 1 − 2ΣPG/(ΣP + ΣG); Adam, lr 5 × 10⁻³. Gradient norm per parameter group at steps 1
  and 2. d_rel = mean_i ‖Ẑ_i − Z⁰_i‖ / ‖Z⁰_i‖ at step 10. Dice at step 10.
- Part C (no decoder): fit R to a target dU* by MSE, 300 Adam steps, lr 5 × 10⁻³. dU*_i = δ‖U_i‖v_i inside S (the GT
  region on the 32 × 32 grid, area ≥ 0.5), 0 outside, δ = 0.3. *shared*: one random unit vector v for all positions;
  *varied*: a new random unit vector v_i per position.
  e_in = ‖R_S − dU*_S‖ / ‖dU*_S‖ (error inside S); leak = mean_{i∉S}(‖R_i‖/‖U_i‖) / δ (change outside S).

Decision rules (fixed before the run):
1. Gradient flow: every parameter group gets a non-zero gradient by step 2.
2. Output change: d_rel of the refiner ≥ 0.5 × d_rel of direct.
3. Localized correction: e_in ≤ 0.3 and leak ≤ 0.1 (shared target) in ≥ 90% of cases.
The refiner is compatible if rules 1–3 pass. The varied target is reported, not judged.

## Results

| Arm | ‖Y‖ at start | Grad W_out, step 1 | Grad W_in, step 2 | Grad mixer, step 2 | d_rel, step 10 | Dice, step 10 | Shared: e_in / leak | Cases passing rule 3 | Varied: e_in / leak |
|---|---|---|---|---|---|---|---|---|---|
| mamba_original | 0.010 | 0.64 | 0.036 | 0.008 | 0.42 | 85.16 | 0.002 / 0.002 | 100% | 0.33 / 0.007 |
| mamba | 0.010 | 2.17 | 2.31 | 0.51 | 0.96 | 91.50 | 0.018 / 0.007 | 100% | 0.60 / 0.027 |
| linear | 0.649 | 3.93 | 0.59 | 0.22 | 0.94 | 93.77 | 0.140 / 0.098 | 80% | 0.78 / 0.043 |
| cnn | 0.156 | 3.78 | 1.59 | 0.98 | 0.92 | 92.69 | 0.149 / 0.021 | 94% | 0.88 / 0.020 |
| direct | — | (Z: 0.67) | — | — | 0.20 | 76.73 | — | — | — |

Frozen MedSAM on these 50 cases (sp0.2): Dice 37.57 (H2, same images and prompt).
At step 1 only W_out gets a gradient in every refiner: W_out = 0 blocks the gradient to W_in and the mixer.

Legend: arms as in the table above. Grad = L2 norm of the gradient of that parameter group. Varied, region > 33
positions (26 cases): e_in 0.62 (mamba_original) to 0.93 (cnn).

## Verdict

**The refiner is compatible: rules 1–3 pass for mamba (with LayerNorm).**
1. A signal reaches every part by step 2. In mamba_original the signal is about 60 times weaker (W_in 0.036 against
   2.31), because the Mamba output starts at norm 0.010. LayerNorm removes this.
2. With a correct signal, every refiner changes the embedding more than direct optimization in 10 steps (d_rel 0.92–0.96
   against 0.20) and lifts sp0.2 from 37.57 to 91.5–93.8.
3. Mamba makes the most localized correction: error 0.018 inside the region and 0.7% change outside. Linear leaks
   about 10% outside the region and fails rule 3 in 20% of cases. This is the first result where the scan helps.
4. Limit: no refiner can make a different correction at every position (varied target: e_in 0.33–0.88). All
   corrections pass through the d = 32 (36) channel output W_out Y_i, so at each position they lie in the same
   ≤ 33-dimensional subspace of the 1024 subband values. Whether this matters depends on the correction MedSAM needs:
   T2 measures its rank.

## Limits

One prompt (sp0.2), one seed, 50 images, synthetic targets in Part C.
