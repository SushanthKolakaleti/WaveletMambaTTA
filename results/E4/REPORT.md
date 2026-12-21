# E4: Wavelet KL + wavelet DCR (direct latent)

**Updated:** 2026-12-14 10:05 IST  
**Branch:** `E4(Wavelet-KL-and-DCR)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

Both CEB terms are computed inside the four subbands, and the variable is still Z (direct latent refinement). This answers Stage I: does the full wavelet-domain CEB beat the conference method? E4 is also the 'direct wavelet refinement' baseline of Stage II. For that comparison, the run also does a learning-rate sweep and a fixed-step check on the BKAI training split.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E4 | E1 | Both CEB terms in the subbands | β L_WKL + L_WDCR + λ L_EM | μ_b^s, 4 × 1024 positions | Z (1,048,576 values) | adaptive, ≤ 100 | nothing |

Legend: E4 = wavelet KL + wavelet DCR, variable Z; E1 = CEB-MedSAM.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E4 vs E0

| Prompt | n | E4 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.21 | 96.52 | -0.32 | [-0.47, -0.19] | 1.3e-09 |
| lp0.2 | 200 | 89.12 | 90.30 | -1.17 | [-1.79, -0.55] | 4.3e-09 |
| pp | 200 | 96.86 | 96.64 | +0.22 | [+0.14, +0.33] | 8.5e-24 |
| sp0.1 | 200 | 80.37 | 71.44 | +8.93 | [+8.00, +9.91] | 8.7e-33 |
| sp0.2 | 200 | 47.17 | 38.68 | +8.49 | [+7.68, +9.35] | 6.9e-34 |

Mean over the five prompts: E4 81.95, E0 78.72, gain +3.23 points.

Legend: E4 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E4 vs E1

| Prompt | n | E4 Dice | E1 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.21 | 96.17 | +0.03 | [+0.01, +0.06] | 3e-08 |
| lp0.2 | 200 | 89.12 | 88.93 | +0.19 | [+0.05, +0.34] | 0.0045 |
| pp | 200 | 96.86 | 96.88 | -0.02 | [-0.03, -0.01] | 7.9e-05 |
| sp0.1 | 200 | 80.37 | 80.15 | +0.22 | [-0.02, +0.50] | 0.22 |
| sp0.2 | 200 | 47.17 | 47.50 | -0.34 | [-0.82, +0.16] | 0.0035 |

Mean over the five prompts: E4 81.95, E1 81.93, gain +0.02 points.

Legend: E4 = this arm; E1 = CEB-MedSAM (conference method). pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.786 | 3.643 | 12.821 | 0.002 | 0.003 | 3.280 | 4.436 | 3.337 | 0.001 | 0.010 | 0.075 | 0.088 | 0.140 | 0.232 | 1048576 |
| lp0.2 | 81.002 | 13.909 | 44.741 | 0.013 | 0.016 | 1.995 | 23.524 | 5.437 | 0.001 | 0.016 | 0.098 | 0.112 | 0.166 | 0.361 | 1048576 |
| pp | 93.971 | 2.704 | 8.376 | 0.001 | 0.002 | 4.785 | 1.345 | 3.140 | 0.001 | 0.010 | 0.073 | 0.086 | 0.137 | 0.222 | 1048576 |
| sp0.1 | 67.753 | 22.197 | 52.792 | 0.017 | 0.018 | 32.133 | 0.150 | 10.598 | 0.002 | 0.028 | 0.150 | 0.165 | 0.219 | 0.669 | 1048576 |
| sp0.2 | 31.481 | 54.811 | 91.968 | 0.036 | 0.036 | 68.498 | 0.041 | 15.857 | 0.003 | 0.040 | 0.173 | 0.186 | 0.232 | 1.001 | 1048576 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      76.542 |            4.700 |       92.320 |    97.306 |       39.999 |
| 0.001 |      76.959 |            5.193 |       92.129 |    97.333 |       41.416 |
| 0.002 |      77.676 |            7.033 |       91.242 |    97.374 |       44.411 |
| 0.005 |      78.225 |           10.187 |       87.398 |    97.424 |       49.852 |

## Fixed-step check (no early stop; BKAI training split, first 50 images, seed 0)

|   checkpoint |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |   dz_cos_lp0.2 |   dz_cos_pp |   dz_cos_sp0.2 |
|-------------:|-------------:|----------:|-------------:|---------------:|------------:|---------------:|
|       10.000 |       88.735 |    97.426 |       45.935 |          0.042 |       0.040 |          0.040 |
|       25.000 |       83.541 |    97.212 |       50.695 |          0.042 |       0.040 |          0.040 |
|       50.000 |       73.816 |    96.680 |       54.509 |          0.042 |       0.040 |          0.040 |
|      100.000 |       55.362 |    91.823 |       56.458 |          0.042 |       0.040 |          0.040 |

## Notes

- Stage I result uses lr = 2e-3 (same as E1). Best lr on the tuning data: 0.005.
- E4t = E4 with the tuned lr (suffix t = tuned learning rate). Stage II arms are compared with E4t. Files: E4t_results.csv, E4t_summary_vs_*.csv.
