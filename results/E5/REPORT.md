# E5: Linear residual adapter

**Updated:** 2026-12-14 10:05 IST  
**Branch:** `E5(Linear-residual-adapter)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position and outputs a residual for each subband. Its last layer starts at zero, so step 0 gives the frozen MedSAM mask. Only φ (67,648 values) is optimized, and φ is reset for every image. Mixer of this arm: position-wise Linear(32, 32): no spatial context. The learning rate is tuned on the BKAI training split (same sweep for every Stage II arm), and the chosen value is written into configs/arms/E5.yaml. Question: does this generated correction beat direct optimization (E4)?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E5 | E4 | Linear residual adapter | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (67,648) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E5 = linear residual adapter; E4 = direct refinement with the same loss.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Mixer: position-wise Linear(32, 32): no spatial context. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E5 vs E0

| Prompt | n | E5 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.48 | 96.52 | -0.05 | [-0.09, -0.00] | 5e-09 |
| lp0.2 | 200 | 90.78 | 90.30 | +0.48 | [+0.16, +0.88] | 0.27 |
| pp | 200 | 96.55 | 96.64 | -0.09 | [-0.12, -0.07] | 2e-24 |
| sp0.1 | 200 | 73.76 | 71.44 | +2.32 | [+1.72, +2.97] | 2.2e-13 |
| sp0.2 | 200 | 38.86 | 38.68 | +0.17 | [-0.26, +0.61] | 0.36 |

Mean over the five prompts: E5 79.28, E0 78.72, gain +0.57 points.

Legend: E5 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E5 vs E4t

| Prompt | n | E5 Dice | E4t Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.48 | 95.75 | +0.73 | [+0.50, +0.99] | 5.4e-14 |
| lp0.2 | 200 | 90.78 | 85.16 | +5.62 | [+4.26, +7.22] | 1.8e-25 |
| pp | 200 | 96.55 | 96.93 | -0.38 | [-0.52, -0.27] | 3.5e-22 |
| sp0.1 | 200 | 73.76 | 83.69 | -9.93 | [-10.89, -9.01] | 1.6e-34 |
| sp0.2 | 200 | 38.86 | 52.42 | -13.57 | [-14.55, -12.63] | 1.4e-34 |

Mean over the five prompts: E5 79.28, E4t 82.79, gain -3.51 points.

Legend: E5 = this arm; E4t = E4 with the tuned learning rate. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.265 | 3.226 | 11.047 | 0.001 | 0.003 | 3.741 | 3.307 | 3.495 | 0.002 | 0.047 | 0.071 | 0.078 | 0.122 | 0.218 | 67648 |
| lp0.2 | 83.530 | 11.827 | 40.572 | 0.008 | 0.012 | 2.297 | 18.533 | 6.075 | 0.005 | 0.080 | 0.105 | 0.112 | 0.157 | 0.358 | 67648 |
| pp | 93.415 | 3.024 | 9.370 | 0.001 | 0.002 | 5.684 | 0.980 | 3.513 | 0.002 | 0.048 | 0.072 | 0.079 | 0.123 | 0.225 | 67648 |
| sp0.1 | 59.082 | 27.770 | 59.687 | 0.019 | 0.020 | 40.883 | 0.052 | 11.810 | 0.013 | 0.146 | 0.157 | 0.163 | 0.203 | 0.675 | 67648 |
| sp0.2 | 24.552 | 60.756 | 99.158 | 0.037 | 0.038 | 75.441 | 0.015 | 19.352 | 0.020 | 0.192 | 0.197 | 0.202 | 0.230 | 1.115 | 67648 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      75.689 |            3.107 |       92.276 |    97.263 |       37.527 |
| 0.001 |      75.691 |            3.547 |       92.286 |    97.262 |       37.524 |
| 0.002 |      75.729 |            4.320 |       92.412 |    97.252 |       37.523 |
| 0.005 |      75.948 |            8.627 |       92.555 |    97.217 |       38.071 |

## Notes

- Learning rate 0.005, chosen by the sweep below. Baseline of Stage II: E4t.
