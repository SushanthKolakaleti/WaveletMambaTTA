# E16: Reliability-weighted subband DCR

**Updated:** 2026-12-14 14:38 IST  
**Branch:** `E16(Reliability-weighted-DCR)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

E9 with the same fixed reliability weights r_i^s on the per-position contrastive terms.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E16 | E9 | Reliability weights on contrastive refinement | Σ_s w_s[β L_KL^s + L_RDCR^s] + λ L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E16 = E9 + reliability-weighted DCR; E9 = multidirectional Mamba.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Reliability: r_i^s = 2 a b / (a² + b² + ε), a = ‖U_i^s‖ of Z⁰, b = ‖V_i^s‖ of Z′ (fixed, no gradient). L_RKL^s = Σ_i r_i^s ℓ_KL^{i,s} / (Σ_i r_i^s + ε), L_RDCR^s the same with ℓ_DCR. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E16 vs E0

| Prompt | n | E16 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | -0.01 | [-0.01, -0.00] | 2.6e-05 |
| lp0.2 | 200 | 90.38 | 90.30 | +0.08 | [+0.01, +0.20] | 0.3 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.01, -0.00] | 0.0065 |
| sp0.1 | 200 | 71.58 | 71.44 | +0.14 | [-0.07, +0.35] | 2e-09 |
| sp0.2 | 200 | 38.57 | 38.68 | -0.12 | [-0.19, -0.05] | 0.014 |

Mean over the five prompts: E16 78.74, E0 78.72, gain +0.02 points.

Legend: E16 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E16 vs E9

| Prompt | n | E16 Dice | E9 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | +0.00 | [-0.00, +0.00] | 0.27 |
| lp0.2 | 200 | 90.38 | 90.38 | -0.00 | [-0.00, +0.00] | 0.7 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.00, +0.00] | 0.43 |
| sp0.1 | 200 | 71.58 | 71.57 | +0.01 | [-0.00, +0.02] | 0.75 |
| sp0.2 | 200 | 38.57 | 38.57 | -0.00 | [-0.01, +0.00] | 0.92 |

Mean over the five prompts: E16 78.74, E9 78.73, gain +0.00 points.

Legend: E16 = this arm; E9 = multidirectional mamba. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.336 | 3.212 | 11.048 | 0.001 | 0.003 | 3.627 | 3.343 | 3.000 | 0.000 | 0.019 | 0.024 | 0.024 | 0.021 | 0.185 | 76448 |
| lp0.2 | 82.923 | 12.110 | 40.830 | 0.007 | 0.012 | 2.230 | 19.754 | 3.088 | 0.000 | 0.019 | 0.024 | 0.025 | 0.021 | 0.190 | 76448 |
| pp | 93.566 | 2.946 | 9.188 | 0.001 | 0.002 | 5.444 | 1.073 | 3.000 | 0.000 | 0.019 | 0.024 | 0.024 | 0.021 | 0.186 | 76448 |
| sp0.1 | 56.448 | 29.809 | 61.983 | 0.019 | 0.020 | 43.507 | 0.064 | 3.412 | 0.000 | 0.021 | 0.025 | 0.025 | 0.023 | 0.209 | 76448 |
| sp0.2 | 24.336 | 61.144 | 98.776 | 0.037 | 0.037 | 75.656 | 0.018 | 3.743 | 0.000 | 0.022 | 0.025 | 0.026 | 0.025 | 0.225 | 76448 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Notes

- Learning rate 0.002 (from E9).
