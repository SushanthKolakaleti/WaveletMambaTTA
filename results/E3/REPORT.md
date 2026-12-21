# E3: Spatial KL + wavelet DCR

**Updated:** 2026-12-14 10:04 IST  
**Branch:** `E3(Spatial-KL-wavelet-DCR)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

Same as E1, except that dense contrastive refinement is computed inside each subband. A sample of subband s competes only with the other positions of subband s of the augmented embedding. The compression term stays spatial. The variable is still Z.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E3 | E1 | Contrastive term in the subbands | β L_KL + L_WDCR + λ L_EM | KL: μ_b; DCR: μ_b^s | Z | adaptive, ≤ 100 | nothing |

Legend: E3 = spatial KL + wavelet DCR; E1 = CEB-MedSAM.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E3 vs E0

| Prompt | n | E3 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.15 | 96.52 | -0.38 | [-0.56, -0.22] | 1.9e-10 |
| lp0.2 | 200 | 88.95 | 90.30 | -1.35 | [-1.99, -0.70] | 1e-09 |
| pp | 200 | 96.87 | 96.64 | +0.23 | [+0.15, +0.34] | 1.2e-23 |
| sp0.1 | 200 | 80.49 | 71.44 | +9.05 | [+8.11, +10.02] | 7.7e-33 |
| sp0.2 | 200 | 47.54 | 38.68 | +8.86 | [+8.08, +9.69] | 5.7e-34 |

Mean over the five prompts: E3 82.00, E0 78.72, gain +3.28 points.

Legend: E3 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E3 vs E1

| Prompt | n | E3 Dice | E1 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.15 | 96.17 | -0.03 | [-0.13, +0.03] | 0.00089 |
| lp0.2 | 200 | 88.95 | 88.93 | +0.02 | [-0.11, +0.14] | 0.8 |
| pp | 200 | 96.87 | 96.88 | -0.01 | [-0.02, +0.00] | 0.5 |
| sp0.1 | 200 | 80.49 | 80.15 | +0.34 | [+0.11, +0.60] | 0.00067 |
| sp0.2 | 200 | 47.54 | 47.50 | +0.04 | [-0.36, +0.47] | 0.16 |

Mean over the five prompts: E3 82.00, E1 81.93, gain +0.07 points.

Legend: E3 = this arm; E1 = CEB-MedSAM (conference method). pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.685 | 3.729 | 13.226 | 0.002 | 0.003 | 3.238 | 4.619 | 3.388 | 0.001 | 0.012 | 0.077 | 0.088 | 0.139 | 0.224 | 1048576 |
| lp0.2 | 80.734 | 14.127 | 45.053 | 0.013 | 0.016 | 1.962 | 24.028 | 5.633 | 0.001 | 0.019 | 0.104 | 0.116 | 0.175 | 0.361 | 1048576 |
| pp | 93.991 | 2.688 | 8.333 | 0.001 | 0.002 | 4.734 | 1.378 | 3.158 | 0.001 | 0.012 | 0.074 | 0.084 | 0.134 | 0.215 | 1048576 |
| sp0.1 | 67.913 | 22.088 | 52.634 | 0.017 | 0.018 | 31.965 | 0.160 | 10.588 | 0.003 | 0.032 | 0.161 | 0.176 | 0.247 | 0.658 | 1048576 |
| sp0.2 | 31.772 | 54.462 | 91.386 | 0.036 | 0.036 | 68.206 | 0.043 | 16.060 | 0.004 | 0.046 | 0.197 | 0.212 | 0.279 | 0.991 | 1048576 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.
