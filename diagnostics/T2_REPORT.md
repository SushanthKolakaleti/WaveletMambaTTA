# T2: oracle latent optimization

**Updated:** 2026-12-25 10:45 IST
**Branch:** `T2(Oracle-latent-optimization)`. A diagnostic test, not a method arm.

## Why this test

T1 showed that the refiner can carry a correction when the signal is correct. T2 checks the second link of the chain
architecture → latent → objective: can the frozen MedSAM decoder produce the correct mask from some embedding, for
every box type? It also measures the size, the spread and the rank of the correction, because T1 found that a
refiner correction lies in a ≤ 33-dimensional subspace per position.

## Setup

- Data: BKAI training images 0–49, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seed 0 (250 cases).
- Variable: Z itself. Loss: BCE + Dice on the ground truth (diagnostic only). Adam, lr 5 × 10⁻³, 100 fixed steps.
- Script: `t2_oracle_latent.py`. Rows: `results/t2_*.csv`. Summaries: `results/t2_summary_dice.csv`, `t2_summary_final.csv`.
  Final embeddings of oracle_kn (for T3 and T4): `outputs/t2_oracle/` (not tracked).

| Arm ID | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| oracle_kn | frozen | Z optimized with the GT loss; magnitude preservation Ẑ_i = ‖Z⁰_i‖Z_i/‖Z_i‖ (as in the method) | GT mask | Z (1,048,576) | 100 fixed | nothing |
| oracle_free | oracle_kn | no magnitude preservation (Ẑ = Z) | GT mask | Z | 100 fixed | nothing |

Equations:
- Loss: L = BCE(P, G) + 1 − 2ΣPG/(ΣP + ΣG).
- FN% = 100|G \ M|/|G|; FP% = 100|M \ G|/|G|; FN_out% = 100|(G \ M) outside the box|/|G|.
- d_rel = mean_i ‖Ẑ_i − Z⁰_i‖/‖Z⁰_i‖.
- Correction dU = 𝒲(Ẑ) − 𝒲(Z⁰) on the 32 × 32 subband grid (1024 positions × 1024 values).
  rank90 = number of singular values of dU that hold 90% of its energy. share_in = share of the energy of dU at
  positions inside the GT region (32 × 32, area ≥ 0.5); region_frac = share of positions inside the region.

Decision rule (fixed before the run): the latent can carry the correction if oracle_kn reaches mean Dice ≥ 95 on
every prompt.

## Results

Dice by step (oracle_kn; oracle_free differs by ≤ 0.8 points at any step):

| Step | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean |
|---|---|---|---|---|---|---|
| 0 (frozen) | 97.27 | 97.11 | 92.25 | 68.75 | 37.57 | 78.59 |
| 10 | 98.05 | 98.04 | 98.01 | 96.31 | 76.73 | 93.43 |
| 25 | 98.07 | 98.07 | 98.06 | 97.99 | 97.42 | 97.92 |
| 100 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 |

Errors and the size of the change (oracle_kn):

| Prompt | Frozen FN% | Frozen FP% | Frozen FN_out% | Step-100 FN% | Step-100 FP% | Step-100 FN_out% | d_rel | rank90 | share_in (region_frac 0.053) |
|---|---|---|---|---|---|---|---|---|---|
| pp | 4.35 | 1.00 | 0.23 | 2.10 | 1.73 | 0.22 | 0.13 | 85 | 0.205 |
| lp0.1 | 3.02 | 2.75 | 0.00 | 2.10 | 1.73 | 0.00 | 0.14 | 95 | 0.190 |
| lp0.2 | 1.58 | 15.70 | 0.00 | 2.09 | 1.74 | 0.00 | 0.21 | 122 | 0.105 |
| sp0.1 | 46.98 | 0.05 | 19.65 | 2.09 | 1.74 | 1.57 | 0.36 | 88 | 0.051 |
| sp0.2 | 76.57 | 0.01 | 51.17 | 2.09 | 1.75 | 2.01 | 0.50 | 72 | 0.053 |

Legend: arms as above. With sp0.2, 51.27% of the polyp lies outside the box.

## Verdict

**The latent can carry the correction: the rule passes on every prompt.**
1. Every prompt reaches the same Dice, 98.08, and the same errors (FN 2.1%, FP 1.7%). This is a resolution limit of the
   256 × 256 decoder output, not a limit of the latent.
2. The box does not limit the mask. With sp0.2, half of the polyp lies outside the box, and the embedding recovers it
   (missed pixels outside the box: 51.17% → 2.01%).
3. Shrunk boxes need a large change: d_rel 0.50 for sp0.2 against 0.13 for pp. Ten steps (d_rel 0.20) give only 76.73
   on sp0.2.
4. Magnitude preservation does not limit the correction (oracle_free is equal).
5. This oracle correction is not localized: its energy is spread over the grid in proportion to the area (share_in
   0.05 for sp0.2 = region_frac 0.053). Its rank90 is 72–122, above the ≤ 33 dimensions of a refiner correction.
   This Adam solution is one of many corrections that give the same mask, so a lower-rank or localized correction may
   exist. T4 tests whether the refiner finds one.

## Limits

One seed, 50 training images, one lr. The rank and the spread describe the Adam solution, not the smallest correction.
