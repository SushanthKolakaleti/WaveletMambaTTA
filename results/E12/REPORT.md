# E12: HL-only refinement

**Updated:** 2026-12-14 12:34 IST  
**Branch:** `E12(HL-only-refinement)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

E9 with the correction applied to subband HL (detail along the rows) only. The other three subbands stay at their frozen values. The loss still uses all four subbands, with the lr of E9. Question: how much of E14's effect comes from correcting HL?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E12 | E14 (= E9) | Correction to HL only | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E12 = Mamba refiner with the correction on HL only; E14 = E9 = all subbands corrected.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. R^s = 0 for s ≠ HL. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E12 vs E0

| Prompt | n | E12 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | -0.00 | [-0.00, +0.00] | 0.45 |
| lp0.2 | 200 | 90.30 | 90.30 | +0.00 | [+0.00, +0.00] | 0.12 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.00, +0.00] | 0.93 |
| sp0.1 | 200 | 71.44 | 71.44 | -0.00 | [-0.01, +0.01] | 0.85 |
| sp0.2 | 200 | 38.68 | 38.68 | +0.00 | [-0.01, +0.01] | 0.44 |

Mean over the five prompts: E12 78.72, E0 78.72, gain +0.00 points.

Legend: E12 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E12 vs E9

| Prompt | n | E12 Dice | E9 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | +0.01 | [+0.00, +0.01] | 0.00085 |
| lp0.2 | 200 | 90.30 | 90.38 | -0.08 | [-0.19, -0.01] | 0.33 |
| pp | 200 | 96.64 | 96.64 | +0.00 | [+0.00, +0.01] | 0.0011 |
| sp0.1 | 200 | 71.44 | 71.57 | -0.14 | [-0.35, +0.08] | 1.4e-09 |
| sp0.2 | 200 | 38.68 | 38.57 | +0.12 | [+0.05, +0.19] | 0.0047 |

Mean over the five prompts: E12 78.72, E9 78.73, gain -0.02 points.

Legend: E12 = this arm; E9 = multidirectional mamba. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.349 | 3.202 | 11.022 | 0.001 | 0.003 | 3.623 | 3.332 | 3.000 | 0.000 | 0.000 | 0.001 | 0.022 | 0.001 | 0.183 | 76448 |
| lp0.2 | 82.812 | 12.186 | 40.775 | 0.007 | 0.012 | 2.242 | 19.973 | 3.000 | 0.000 | 0.000 | 0.001 | 0.022 | 0.001 | 0.183 | 76448 |
| pp | 93.573 | 2.942 | 9.188 | 0.001 | 0.002 | 5.427 | 1.085 | 3.000 | 0.000 | 0.000 | 0.001 | 0.022 | 0.001 | 0.183 | 76448 |
| sp0.1 | 56.282 | 30.024 | 62.193 | 0.019 | 0.021 | 43.671 | 0.068 | 3.010 | 0.000 | 0.000 | 0.001 | 0.022 | 0.001 | 0.183 | 76448 |
| sp0.2 | 24.433 | 61.137 | 98.773 | 0.037 | 0.037 | 75.558 | 0.019 | 3.065 | 0.000 | 0.000 | 0.001 | 0.022 | 0.001 | 0.186 | 76448 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Notes

- Learning rate 0.002 (from E9). Baseline E14 = E9 (same configuration).
