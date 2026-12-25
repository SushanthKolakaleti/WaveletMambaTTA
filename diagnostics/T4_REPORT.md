# T4: does the refiner learn the correction from a supervised signal?

**Updated:** 2026-12-25 11:35 IST
**Branch:** `T4(Supervised-refiner-test)`. A diagnostic test, not a method arm.

## Why this test

T2 showed that direct optimization of Z reaches the correct mask on every prompt. T3 showed that the label-free terms
do not point to that correction. T4 closes the loop on the refiner: with a correct per-image signal, does the Mamba
refiner reach what direct optimization reaches, and how fast? It also tests whether the refiner can copy the exact
T2 correction, whose rank is above the ≤ 33 dimensions of a refiner output (T1, T2).

## Setup

- Data: the T2 cases (BKAI training images 0–49, 5 prompts, seed 0; 250 cases). Adam, lr 5 × 10⁻³, 100 fixed steps.
  The variable is reset for every image (the test-time setting).
- Script: `t4_supervised_refiner.py`. Rows: `results/t4_*.csv`. Summaries: `results/t4_summary_dice.csv`, `t4_summary_final.csv`.

| Arm ID (variable / signal) | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| direct / mask | — | Z with the GT mask loss (= T2 oracle_kn) | GT mask | Z (1,048,576) | 100 fixed | nothing |
| mamba / mask | direct / mask | the E9 refiner + LayerNorm | GT mask | φ (76,448) | 100 fixed | nothing |
| mamba_original / mask | mamba / mask | the E9 refiner, no LayerNorm | GT mask | φ (76,448) | 100 fixed | nothing |
| linear / mask | mamba / mask | position-wise linear refiner + LayerNorm | GT mask | φ (76,120) | 100 fixed | nothing |
| mamba, mamba_original, linear / latent | the same refiner / mask | match the T2 embedding Z* | Z* (T2) | φ | 100 fixed | nothing |

Equations:
- mask signal: L = BCE(P, G) + 1 − 2ΣPG/(ΣP + ΣG).
- latent signal: L = ‖𝒲(Ẑ) − 𝒲(Z*)‖² / ‖𝒲(Z*) − 𝒲(Z⁰)‖²; e_lat = √L at the end (1 = no progress, 0 = exact copy).
- first95 = first recorded step (3, 10, 25, 50, 100) with Dice ≥ 95; 101 if never.

Decision rule (fixed before the run): the refiner learns the correction if mamba / mask reaches mean Dice ≥ 95 on every
prompt within 100 steps.

## Results

Mask signal, Dice by step:

| Arm | Step | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean |
|---|---|---|---|---|---|---|---|
| direct | 10 | 98.05 | 98.04 | 98.01 | 96.31 | 76.72 | 93.43 |
| mamba | 10 | 97.80 | 97.76 | 97.70 | 97.17 | 91.34 | 96.35 |
| mamba_original | 10 | 97.98 | 97.96 | 97.70 | 96.16 | 85.33 | 95.03 |
| linear | 10 | 97.81 | 97.71 | 97.60 | 97.37 | 93.85 | 96.87 |
| direct | 100 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 |
| mamba | 100 | 98.08 | 98.08 | 98.08 | 98.07 | 98.05 | 98.07 |
| mamba_original | 100 | 98.08 | 98.08 | 98.07 | 98.06 | 98.05 | 98.07 |
| linear | 100 | 98.07 | 98.07 | 98.07 | 98.07 | 98.01 | 98.06 |

Frozen MedSAM on these cases: 78.59 (sp0.2 37.57).

Paired difference against direct (mask signal, mean over prompts; 95% bootstrap CI over images):

| Step | mamba − direct | mamba_original − direct | linear − direct |
|---|---|---|---|
| 10 | +2.93 [+2.48, +3.34] | +1.60 [+1.19, +1.99] | +3.44 [+2.99, +3.90] |
| 25 | −0.10 [−0.17, −0.03] | −0.19 [−0.31, −0.11] | −0.05 [−0.10, +0.01] |
| 100 | −0.01 [−0.01, −0.01] | −0.01 [−0.02, −0.01] | −0.02 [−0.04, −0.01] |

First step with Dice ≥ 95 (mean): sp0.2 — direct 25.5, mamba 22.8, linear 21.1, mamba_original 26.5.

Latent signal (copy Z*), step 100:

| Arm | Mean Dice | sp0.2 | e_lat |
|---|---|---|---|
| mamba | 89.55 | 63.54 | 0.68 |
| mamba_original | 87.40 | 55.16 | 0.61 |
| linear | 85.14 | 48.98 | 0.78 |

Legend: arms as in the setup table.

## Verdict

**The refiner learns the correction: the rule passes (mamba ≥ 98.05 on every prompt).**
1. With the mask signal, every refiner reaches the ceiling of direct optimization (98.07 against 98.08), and gets there
   faster: at step 10, mamba is +2.93 points above direct (sp0.2: 91.34 against 76.72).
2. Even the unchanged E9 refiner (no LayerNorm) learns it; it is only slower at the start.
3. No refiner can copy the exact T2 correction (e_lat 0.61–0.78; sp0.2 49–64). The Adam oracle lies outside the
   refiner's ≤ 33-dimensional output space, but the refiner finds another correction that gives the same mask.
4. Mamba has no advantage over linear with the useful signal (linear is +0.51 faster at step 10). Mamba copies the
   latent target better (89.55 against 85.14), which matches its better localization in T1.

In the outcome table of the five-test plan this is "both improve": the refiner and the latent are capable, and the
objective is the bottleneck (T3).

## Limits

One seed, 50 training images, one lr for all variables. The signals use labels; they are diagnostics, not methods.
