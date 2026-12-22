# H3: architectural advantage hypothesis

**Updated:** 2026-12-22 09:01 IST
**Branch:** `H3(Architectural-advantage-hypothesis)`. A novelty check of the project's idea, not an E-series arm.

## Question

Under equal start, normalization, parameter budget and optimization, does Mamba's scan beat refiners without a spatial scan, with the project's label-free objective?

## Method

1. Sweep the learning rate {5e-4, 1e-3, 2e-3, 5e-3, 1e-2} for each refiner on the first 50 BKAI training images (pp, lp0.2, sp0.2, seed 0, adaptive stop).
2. Test each refiner at its best rate on the 200 BKAI test images (5 prompts, seeds 0, 1, 2, adaptive stop).
3. Run the 50 training images again with 100 fixed steps and no early stop.

Equations:
- Refiner: Ũ = U + W_out · LN(mixer(W_in U)), U = 𝒲(Z⁰). W_out = 0 at the start, so Ũ = U. LN = LayerNorm without parameters.
- Objective (the project's, as E9): L = Σ_s ¼ [L_KL^s + L_DCR^s] + λ L_EM, λ = 1e-4.
- Adaptive stop: stop when IoU(mask_t, mask_t−1) ≥ 0.99 three times in a row, or at step 100.

| Arm ID | Baseline | What changed | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| mamba | E9 | E9 refiner + LayerNorm on the Mamba output | augmented-view subbands | refiner weights (76,448) | adaptive, ≤ 100 | nothing; reset per image |
| mamba_local | mamba | each position is its own sequence of length 1: same weights, no exchange | same | same (76,448) | same | same |
| mamba_shuffled | mamba | positions permuted before the scans, restored after; one order per image | same | same (76,448) | same | same |
| linear | mamba | position-wise linear mixer, hidden 36 | same | same (76,120) | same | same |

Legend: E0 = frozen MedSAM; E9 = the project's four-direction Mamba refiner without LayerNorm (stored E-series results). All four arms start from the same weights for the same seed (`linear` has its own shape).

**Decision rule, fixed before the run:** H3 is supported only if mamba − linear, mamba − mamba_local and mamba − mamba_shuffled all lie above 0 (paired 95% bootstrap CI over images).

## Results (BKAI test, 200 images, 3 seeds)

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean Dice | Gain over E0 (78.72) | Stop step | lr |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 96.64 | 96.52 | 90.30 | 71.44 | 38.68 | 78.72 | — | 0 | — |
| E9 | 96.64 | 96.52 | 90.38 | 71.58 | 38.57 | 78.74 | +0.02 | 3.2 | 2e-3 |
| mamba_shuffled | 96.51 | 96.41 | 91.16 | 75.65 | 39.40 | 79.83 | +1.11 | 18.9 | 5e-3 |
| mamba | 96.52 | 96.41 | 91.23 | 75.91 | 39.65 | 79.94 | +1.23 | 18.5 | 5e-3 |
| mamba_local | 96.52 | 96.39 | 91.13 | 76.24 | 39.66 | 79.98 | +1.27 | 18.8 | 5e-3 |
| linear | 96.56 | 96.44 | 91.29 | 76.51 | 39.85 | 80.13 | +1.41 | 20.5 | 5e-3 |

| Comparison | Difference (Dice points) | 95% CI | Images where the first is better |
|---|---|---|---|
| mamba − linear | −0.19 | [−0.27, −0.10] | 34.0% |
| mamba − mamba_local | −0.04 | [−0.09, +0.01] | 42.5% |
| mamba − mamba_shuffled | +0.12 | [+0.07, +0.16] | 69.5% |
| mamba − E9 | +1.21 | [+1.00, +1.42] | 81.5% |

Fixed 100 steps, training images (Dice; frozen 75.69): linear 76.90, mamba 77.39, mamba_shuffled 77.43, mamba_local 77.54.

Legend: pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size). Stop step = mean adaptive stop step.

## Verdict

**H3 is not supported.**
- The linear refiner is better than Mamba by 0.19 points.
- Mamba without exchange equals Mamba (−0.04, CI includes 0).
- Only the shuffled order is slightly worse (−0.12). This is too small to matter.
- LayerNorm fixed the early stop of E9 (stop step 3.2 → 18.5) and gave +1.21 points, for every refiner alike. Part of this gain may come from the higher learning rate (5e-3 vs 2e-3 for E9).
- All refiners stay far below the direct method E1 (81.93, +3.21 over E0).

## Limits

One dataset, clean images. The rate sweep chose 5e-3 for all arms; 1e-2 was worse for all.

## Files

- `novelty/common.py`, `novelty/run_h3.py`, `novelty/summarize.py`.
- `novelty/results/`: test_*.csv, tuning_*.csv, fixed_*.csv, best_*.json, summary.csv, differences.csv, tuning_summary.csv, fixed_summary.csv.
