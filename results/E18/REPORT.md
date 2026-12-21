# E18: Complete framework

**Updated:** 2026-12-14 15:10 IST  
**Branch:** `E18(Complete-framework)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

E9 with all three reliability components: reliability-weighted subband KL (E15), reliability-weighted subband DCR (E16) and the reliable segmentation loss (E17, same λ_R). It is compared with E9, with the conference method E1 and with frozen MedSAM E0.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E18 | E9 | All reliability components | Σ_s w_s[β L_RKL^s + L_RDCR^s] + λ_R L_RSEG | as E17 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E18 = complete framework; E9 = multidirectional Mamba; E1 = CEB-MedSAM; E0 = frozen MedSAM.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Reliability: r_i^s = 2 a b / (a² + b² + ε), a = ‖U_i^s‖ of Z⁰, b = ‖V_i^s‖ of Z′ (fixed, no gradient). L_RKL^s = Σ_i r_i^s ℓ_KL^{i,s} / (Σ_i r_i^s + ε), L_RDCR^s the same with ℓ_DCR. L_RSEG: P⁰ = D(Z⁰, E_p(b)), P′ = D(Z′, E_p(b)), r_p = 1 − |P⁰_p − P′_p|, 𝒞_F = {min(P⁰, P′) ≥ 0.95}, 𝒞_B = {max(P⁰, P′) ≤ 0.05}; L_RSEG = −Σ_{𝒞_F} r_p log P_φ,p / (Σ_{𝒞_F} r_p + ε) − Σ_{𝒞_B} r_p log(1 − P_φ,p) / (Σ_{𝒞_B} r_p + ε). Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E18 vs E0

| Prompt | n | E18 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | -0.00 | [-0.02, +0.01] | 0.13 |
| lp0.2 | 200 | 90.58 | 90.30 | +0.29 | [+0.11, +0.51] | 0.086 |
| pp | 200 | 96.68 | 96.64 | +0.04 | [+0.02, +0.05] | 3.4e-10 |
| sp0.1 | 200 | 74.67 | 71.44 | +3.23 | [+2.73, +3.76] | 6.4e-32 |
| sp0.2 | 200 | 41.98 | 38.68 | +3.30 | [+2.80, +3.82] | 6.9e-33 |

Mean over the five prompts: E18 80.09, E0 78.72, gain +1.37 points.

Legend: E18 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E18 vs E1

| Prompt | n | E18 Dice | E1 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.17 | +0.35 | [+0.23, +0.50] | 5.8e-12 |
| lp0.2 | 200 | 90.58 | 88.93 | +1.65 | [+1.04, +2.27] | 6.9e-14 |
| pp | 200 | 96.68 | 96.88 | -0.21 | [-0.30, -0.13] | 8.7e-22 |
| sp0.1 | 200 | 74.67 | 80.15 | -5.48 | [-6.20, -4.79] | 1.5e-32 |
| sp0.2 | 200 | 41.98 | 47.50 | -5.52 | [-6.15, -4.89] | 7.6e-30 |

Mean over the five prompts: E18 80.09, E1 81.93, gain -1.84 points.

Legend: E18 = this arm; E1 = CEB-MedSAM (conference method). pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E18 vs E9

| Prompt | n | E18 Dice | E9 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | +0.01 | [-0.01, +0.02] | 0.65 |
| lp0.2 | 200 | 90.58 | 90.38 | +0.21 | [+0.08, +0.39] | 0.12 |
| pp | 200 | 96.68 | 96.64 | +0.04 | [+0.02, +0.06] | 3.9e-18 |
| sp0.1 | 200 | 74.67 | 71.57 | +3.10 | [+2.64, +3.57] | 1.8e-32 |
| sp0.2 | 200 | 41.98 | 38.57 | +3.41 | [+2.88, +3.97] | 7.2e-33 |

Mean over the five prompts: E18 80.09, E9 78.73, gain +1.35 points.

Legend: E18 = this arm; E9 = multidirectional mamba. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.347 | 3.200 | 11.155 | 0.001 | 0.003 | 3.577 | 3.388 | 3.025 | 0.000 | 0.019 | 0.024 | 0.025 | 0.021 | 0.199 | 76448 |
| lp0.2 | 83.227 | 11.615 | 39.772 | 0.007 | 0.011 | 2.196 | 19.192 | 3.342 | 0.000 | 0.021 | 0.025 | 0.025 | 0.022 | 0.217 | 76448 |
| pp | 93.635 | 2.920 | 9.106 | 0.001 | 0.002 | 5.343 | 1.110 | 3.023 | 0.000 | 0.019 | 0.024 | 0.025 | 0.021 | 0.199 | 76448 |
| sp0.1 | 60.310 | 27.601 | 58.823 | 0.019 | 0.020 | 39.603 | 0.116 | 6.575 | 0.001 | 0.036 | 0.034 | 0.033 | 0.033 | 0.408 | 76448 |
| sp0.2 | 27.175 | 59.264 | 96.503 | 0.037 | 0.037 | 72.805 | 0.037 | 8.902 | 0.002 | 0.047 | 0.042 | 0.041 | 0.043 | 0.554 | 76448 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Notes

- lr 0.002 (from E9), λ_R 3.0 (from E17).
