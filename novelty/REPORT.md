# H2: loss guidance hypothesis

**Updated:** 2026-12-22 09:01 IST
**Branch:** `H2(Loss-guidance-hypothesis)`. A novelty check of the project's idea, not an E-series arm.

## Question

Does the project's label-free objective give the refiner enough information to learn useful corrections?

## Method

The variable and the optimizer stay fixed. Only the guidance changes.

1. Take the first 50 BKAI training images and the prompts pp, lp0.2 and sp0.2 (150 cases, seed 0).
2. Measure on the frozen model: the gradient agreement, and the share of errors that the second view repeats.
3. Run each (variable, guidance) pair for 100 fixed steps without early stop, and record Dice at steps 3, 10, 25, 50 and 100.

Equations:
- Label-free objective of the project: L = Σ_s ¼ [L_KL^s + L_DCR^s] + λ L_EM, λ = 1e-4.
- L_KL^s = κ_b A_C(κ_e) · mean_i (1 − μ_e,i^s · μ_b,i^s), with μ_b^s the unit directions of the target's subband s.
- L_DCR^s = InfoNCE: a vMF sample of position i must match position i of the target better than every other position.
- grad_cos = cos(∇_Z L_label-free, ∇_Z L_ground-truth) at Z⁰. 1 = same direction, 0 = unrelated.
- FN shared = |FN⁰ ∩ FN′| / |FN⁰|: share of the frozen model's missed pixels that the second-view prediction also misses (FP likewise).

| Arm ID | Baseline | What changed | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| second_view | frozen | project objective | KL/DCR toward the augmented view Z′ | variable | 100 fixed | nothing |
| own | second_view | control: no new information | KL/DCR toward the image's own Z⁰ | variable | 100 fixed | nothing |
| corrected | second_view | same loss form, correct target | KL/DCR toward Z*, an embedding already corrected with the ground truth | variable | 100 fixed | nothing |
| ground_truth | second_view | supervised upper reference | BCE + Dice on the true mask | variable | 100 fixed | nothing |

Each guidance runs with two variables:
- `mamba`: the four-direction Mamba refiner with LayerNorm, lr 2e-3.
- `direct`: the embedding Z itself, lr 5e-3 (as E4t).
Z* is the result of `direct` + `ground_truth` for the same case.

**Decision rule, fixed before the run:** the label-free objective is not sufficient if corrected − second_view for `mamba` lies above 0 (paired 95% bootstrap CI over cases).

## Results

Frozen model on these 150 cases: Dice 75.69.

| Variable | Guidance | Step 3 | Step 10 | Step 25 | Step 50 | Step 100 | Gain at step 100 |
|---|---|---|---|---|---|---|---|
| mamba | own | 76.03 | 76.13 | 76.43 | 76.67 | 76.79 | +1.10 |
| mamba | second_view | 76.02 | 76.14 | 76.43 | 76.70 | 76.85 | +1.16 |
| mamba | corrected | 76.27 | 77.23 | 78.32 | 79.68 | 82.66 | +6.97 |
| mamba | ground_truth | 84.79 | 95.56 | 97.82 | 98.04 | 98.07 | +22.38 |
| direct | own | 76.95 | 77.46 | 77.18 | 74.98 | 67.93 | −7.76 |
| direct | second_view | 76.81 | 77.37 | 77.15 | 75.00 | 67.88 | −7.81 |
| direct | corrected | 80.86 | 87.94 | 96.22 | 96.09 | 91.24 | +15.55 |
| direct | ground_truth | 83.57 | 90.93 | 97.85 | 98.07 | 98.08 | +22.39 |

| Comparison (step 100) | mamba | 95% CI | direct | 95% CI |
|---|---|---|---|---|
| corrected − second_view | +5.81 | [+4.55, +7.15] | +23.36 | [+18.29, +28.38] |
| second_view − own | +0.06 | [−0.11, +0.22] | −0.05 | [−1.65, +1.50] |
| ground_truth − corrected | +15.41 | [+12.20, +18.67] | +6.84 | [+3.69, +10.27] |

Frozen-model measurements:

| Measurement | pp | lp0.2 | sp0.2 | All |
|---|---|---|---|---|
| Dice, original image | 97.27 | 92.25 | 37.57 | — |
| Dice, second view | 97.08 | 92.14 | 37.23 | — |
| FN pixels the second view also misses | 95.4% | 96.1% | 99.1% | 98.9% |
| FP pixels the second view also predicts | 90.3% | 95.0% | 98.0% | 94.9% |
| grad_cos (mean) | 0.015 | −0.006 | 0.001 | 0.0035 |

Loss values (start → step 100): `mamba` + second_view: KL 0.154 → 0.214, DCR 1.634 → 1.413. `mamba` + corrected: KL 0.614 → 0.537.

## Verdict

**H2 is rejected: the label-free objective does not give enough information.**
1. The second view repeats the frozen model's errors: 98.9% of the missed pixels and 94.9% of the extra pixels. Aligning to it cannot point at the error.
2. The second view adds nothing over the image's own embedding: second_view − own = +0.06 [−0.11, +0.22]. The small label-free gain comes from DCR and entropy sharpening, not from new information.
3. The label-free gradient is unrelated to the useful gradient (grad_cos 0.0035).
4. The same loss form with a correct target helps: +5.81 for `mamba`, +23.36 for `direct`. The limit is the target, not the KL/DCR form.
5. Mamba follows even a correct target slowly (KL 0.614 → 0.537 in 100 steps; 82.66 vs 91.24 for `direct`), but it reaches 98.07 with the ground truth. Mamba's capacity is not the limit.

Note: `direct` with the label-free objective falls below the frozen model after 50 steps (67.9 at step 100). In the E-series, the adaptive stop ends it earlier.

## Limits

One seed, 50 training images, three prompts. `corrected` and `ground_truth` use labels; they are diagnostics, not methods.

## Files

- `novelty/common.py`, `novelty/run_h2.py`, `novelty/summarize.py`.
- `novelty/results/`: runs.csv, frozen.csv (and their per-shard parts), summary_by_step.csv, summary_by_prompt.csv, differences.csv, frozen_summary.csv.
