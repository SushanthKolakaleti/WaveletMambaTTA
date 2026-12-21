# E1w: Control: E1 objective, wavelet variable

**Updated:** 2026-12-14 10:04 IST  
**Branch:** `E1w(Control-wavelet-variable)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is exactly E1's, but the variables are the four Haar subbands U = 𝒲(Z) instead of Z. Haar is orthonormal, so plain gradient descent would give exactly E1. Adam rescales each coordinate, so the two can differ. The question is whether a change of coordinates alone changes the result. Any gain of E2–E4 must be larger than this effect.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E1w | E1 | Variable U = 𝒲(Z) instead of Z | as E1 | as E1 | U (1,048,576 values) | adaptive, ≤ 100 | nothing |

Legend: E1w = E1 objective, wavelet variable (suffix w = wavelet variable); E1 = CEB-MedSAM.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Z̃ = 𝒲⁻¹(U); U initialized at 𝒲(Z⁰). Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E1w vs E0

| Prompt | n | E1w Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.03 | 96.52 | -0.50 | [-0.73, -0.30] | 2.3e-12 |
| lp0.2 | 200 | 87.89 | 90.30 | -2.40 | [-3.58, -1.40] | 1.1e-11 |
| pp | 200 | 96.90 | 96.64 | +0.26 | [+0.18, +0.38] | 1.3e-23 |
| sp0.1 | 200 | 81.00 | 71.44 | +9.56 | [+8.66, +10.51] | 5e-33 |
| sp0.2 | 200 | 48.17 | 38.68 | +9.49 | [+8.71, +10.30] | 1.2e-33 |

Mean over the five prompts: E1w 82.00, E0 78.72, gain +3.28 points.

Legend: E1w = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E1w vs E1

| Prompt | n | E1w Dice | E1 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.03 | 96.17 | -0.14 | [-0.32, -0.04] | 4e-11 |
| lp0.2 | 200 | 87.89 | 88.93 | -1.04 | [-1.83, -0.47] | 8.6e-13 |
| pp | 200 | 96.90 | 96.88 | +0.02 | [+0.02, +0.03] | 1.1e-12 |
| sp0.1 | 200 | 81.00 | 80.15 | +0.85 | [+0.64, +1.08] | 2.6e-22 |
| sp0.2 | 200 | 48.17 | 47.50 | +0.67 | [+0.32, +1.08] | 0.00077 |

Mean over the five prompts: E1w 82.00, E1 81.93, gain +0.07 points.

Legend: E1w = this arm; E1 = CEB-MedSAM (conference method). pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.474 | 3.885 | 14.014 | 0.002 | 0.004 | 3.163 | 4.975 | 3.542 | 0.001 | 0.025 | 0.084 | 0.092 | 0.126 | 0.214 | 1048576 |
| lp0.2 | 79.518 | 17.856 | 51.714 | 0.023 | 0.026 | 1.939 | 33.064 | 6.830 | 0.003 | 0.042 | 0.129 | 0.138 | 0.185 | 0.386 | 1048576 |
| pp | 94.046 | 2.650 | 8.222 | 0.001 | 0.002 | 4.628 | 1.433 | 3.208 | 0.001 | 0.023 | 0.078 | 0.085 | 0.118 | 0.199 | 1048576 |
| sp0.1 | 68.628 | 21.058 | 50.897 | 0.016 | 0.017 | 31.244 | 0.168 | 10.688 | 0.005 | 0.068 | 0.195 | 0.210 | 0.275 | 0.594 | 1048576 |
| sp0.2 | 32.310 | 52.479 | 88.749 | 0.035 | 0.035 | 67.669 | 0.044 | 16.497 | 0.010 | 0.097 | 0.259 | 0.276 | 0.354 | 0.901 | 1048576 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.
