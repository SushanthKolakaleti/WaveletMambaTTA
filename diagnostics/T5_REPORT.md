# T5: a label-free target for missed foreground

**Updated:** 2026-12-25 11:45 IST
**Branch:** `T5(Missed-foreground-objective)`. Pre-check only: no target passed, so no objective was run.

## Why this test

T1, T2 and T4 showed that the refiner and the latent can carry the correction. T3 showed that the label-free terms
cannot find it: KL and DCR ignore the mask, and EM and RSEG grow the mask on missed and extra pixels alike. A new
term needs a label-free target that marks missed foreground and leaves true background alone. As with the earlier
loss candidates, the target is checked offline against the ground truth before any objective is run.

## Step 1: three targets

Data: BKAI training images 0–99, 5 prompts, seed 0 (500 cases). Script: `t5_precheck.py`. Rows: `results/t5pre_*.csv`;
summary: `results/t5pre_summary.csv`.

Label-free sources (frozen MedSAM only):
- M⁰: frozen mask from the given box b. M_exp: frozen mask from b with each side moved out by 20% of its size.
- proto: on the 64 × 64 grid of Z⁰ (unit vectors z_i), f = mean of z_i where P⁰ ≥ 0.95, q = mean of z_i where P⁰ ≤ 0.05
  and outside b expanded by 50%; proto_i = [cos(z_i, f) > cos(z_i, q)], kept inside b expanded by 50%.

| Target | Definition |
|---|---|
| V1 proto | T = M⁰ ∪ proto |
| V2 expand | T = M⁰ ∪ M_exp |
| V3 both | T = M⁰ ∪ (M_exp ∩ proto) |

Scores: Dice(T, G); recovered = |FN⁰ ∩ T|/|FN⁰|; added FP = |T \ M⁰ \ G|/|G|; precision = |(T \ M⁰) ∩ G|/|T \ M⁰|.
Rule (fixed before the run): (a) Dice beats frozen on sp0.1 and sp0.2 (paired 95% CI > 0); (b) on pp, lp0.1, lp0.2 at
most 0.5 points below frozen.

| Target | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Rule |
|---|---|---|---|---|---|---|---|
| frozen | 97.03 | 96.88 | 91.75 | 69.20 | 37.94 | 78.56 | — |
| V1 proto | 88.58 | 85.64 | 79.62 | 89.15 | 89.10 | 86.42 | fails (b) |
| V2 expand | 91.76 | 75.62 | 61.66 | 97.22 | 77.85 | 80.82 | fails (b) |
| V3 both | 95.72 | 93.17 | 87.15 | 94.04 | 75.16 | 89.05 | fails (b) |

| Target | Recovered (pp / sp0.2) | Added FP (pp / lp0.2 / sp0.2) | Precision of new labels (pp / lp0.2 / sp0.1 / sp0.2) |
|---|---|---|---|
| V1 proto | 37.6% / 83.1% | 24.6% / 43.9% / 6.6% | 14.9% / 3.8% / 78.0% / 91.3% |
| V2 expand | 68.1% / 53.1% | 15.4% / 113.6% / 0.1% | 26.1% / 1.5% / 95.8% / 99.8% |
| V3 both | 28.7% / 49.0% | 4.3% / 13.3% / 0.0% | 35.0% / 8.9% / 97.6% / 99.9% |

Result: every target passes (a) and fails (b). When the box cuts the polyp, the new labels are mostly correct
(V1: precision 91.3%, 83.1% of the missed pixels recovered, sp0.2 37.94 → 89.10). When it does not, there is little
to recover and most new labels are wrong (V1 precision 3.8–14.9% on pp and loose boxes).

## Step 2: a gate that decides when to add labels (V4)

Script: `t5_gate.py`, selection and rule: `t5_gate_summary.py`. Rows: `results/t5gate_*.csv`.

- Gate: edge occupancy e = share of the border pixels of b that M⁰ covers (maximum over the boxes). Assumption: a box
  that cuts the polyp leaves M⁰ along its sides.
- V4: T = M⁰ ∪ proto if e > τ, else T = M⁰.
- τ ∈ {0.05, …, 0.95} chosen on training images 0–99 (highest mean Dice). The rule is applied on training images
  100–199 only, which no earlier step used.

Chosen τ = 0.05. Held-out images 100–199:

| Prompt | Frozen | V4 | Gain | 95% CI | Gate on |
|---|---|---|---|---|---|
| pp | 96.88 | 95.96 | −0.91 | [−1.58, −0.37] | 20% |
| lp0.1 | 96.63 | 96.45 | −0.17 | [−0.51, 0.00] | 3% |
| lp0.2 | 90.85 | 90.36 | −0.49 | [−1.22, −0.01] | 5% |
| sp0.1 | 70.45 | 75.72 | +5.27 | [+3.70, +7.04] | 38% |
| sp0.2 | 37.89 | 44.61 | +6.72 | [+3.66, +10.08] | 18% |

Result: rule (a) passes, rule (b) fails (pp −0.91). The gate rarely fires on shrunk boxes: the frozen mask usually
stays inside a shrunk box without reaching its sides (median e on sp0.2 = 0), so e cannot tell a cutting box from a
tight one.

## Verdict

**No label-free target passed the pre-check, so no T5 objective was run** (the rule stops it here).
1. The prototype test of the MedSAM embedding is a strong label-free signal for missed polyp when the box cuts the
   object (precision 91%, 83% of missed pixels recovered on sp0.2).
2. The missing piece is a label-free decision of *when* to add these labels. Edge occupancy does not give it.
3. The objective `t5_objective.py` (E1 or the Mamba refiner + w · L_MR) is written and has a w = 0 check against the
   stored E1 and H3 rows, but it was not run. It is not part of this commit.

Next (not run): pre-check other gates on new held-out images (training images 200–299), for example the change of the
frozen mask under a 20% box expansion, the share of proto inside versus outside the box, or MedSAM's IoU prediction.

## Limits

One seed, training images only. The gate and τ come from one selection round.
