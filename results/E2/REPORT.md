# E2: Wavelet KL + spatial DCR

**Updated:** 2026-12-14 10:04 IST  
**Branch:** `E2(Wavelet-KL-spatial-DCR)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

Same as E1, except that the compression term is computed inside each Haar subband of Z (LL, LH, HL, HH, 256 × 32 × 32 each). In each subband, every position is pulled toward the same position of the augmented subband, and the four subband terms are averaged with w_s = ¼. The contrastive term stays spatial. The variable is still Z.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E2 | E1 | Compression in the subbands | β L_WKL + L_DCR + λ L_EM | KL: μ_b^s = V^s/‖V^s‖; DCR: μ_b | Z | adaptive, ≤ 100 | nothing |

Legend: E2 = wavelet KL + spatial DCR; E1 = CEB-MedSAM.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E2 vs E0

| Prompt | n | E2 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.21 | 96.52 | -0.32 | [-0.46, -0.19] | 4e-10 |
| lp0.2 | 200 | 89.22 | 90.30 | -1.08 | [-1.67, -0.48] | 8.7e-09 |
| pp | 200 | 96.86 | 96.64 | +0.22 | [+0.14, +0.33] | 5.1e-23 |
| sp0.1 | 200 | 80.10 | 71.44 | +8.66 | [+7.77, +9.60] | 9.5e-33 |
| sp0.2 | 200 | 47.11 | 38.68 | +8.43 | [+7.72, +9.16] | 8.4e-34 |

Mean over the five prompts: E2 81.90, E0 78.72, gain +3.18 points.

Legend: E2 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E2 vs E1

| Prompt | n | E2 Dice | E1 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.21 | 96.17 | +0.04 | [+0.02, +0.05] | 2.6e-13 |
| lp0.2 | 200 | 89.22 | 88.93 | +0.29 | [+0.14, +0.47] | 1.4e-14 |
| pp | 200 | 96.86 | 96.88 | -0.02 | [-0.03, -0.01] | 2.3e-11 |
| sp0.1 | 200 | 80.10 | 80.15 | -0.05 | [-0.22, +0.16] | 0.0018 |
| sp0.2 | 200 | 47.11 | 47.50 | -0.39 | [-0.79, -0.03] | 0.0032 |

Mean over the five prompts: E2 81.90, E1 81.93, gain -0.03 points.

Legend: E2 = this arm; E1 = CEB-MedSAM (conference method). pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.788 | 3.638 | 12.832 | 0.002 | 0.003 | 3.293 | 4.412 | 3.310 | 0.001 | 0.024 | 0.075 | 0.085 | 0.127 | 0.290 | 1048576 |
| lp0.2 | 81.114 | 13.644 | 44.572 | 0.012 | 0.015 | 2.018 | 23.102 | 5.337 | 0.002 | 0.038 | 0.104 | 0.115 | 0.160 | 0.439 | 1048576 |
| pp | 93.971 | 2.704 | 8.362 | 0.001 | 0.002 | 4.794 | 1.335 | 3.140 | 0.001 | 0.023 | 0.072 | 0.082 | 0.124 | 0.279 | 1048576 |
| sp0.1 | 67.362 | 22.411 | 53.087 | 0.017 | 0.018 | 32.535 | 0.136 | 10.165 | 0.005 | 0.073 | 0.167 | 0.179 | 0.227 | 0.786 | 1048576 |
| sp0.2 | 31.389 | 54.201 | 91.104 | 0.036 | 0.036 | 68.594 | 0.033 | 15.605 | 0.010 | 0.111 | 0.221 | 0.230 | 0.276 | 1.197 | 1048576 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.
