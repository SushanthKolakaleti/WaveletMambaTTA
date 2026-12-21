# E6: CNN residual adapter

**Updated:** 2026-12-14 10:05 IST  
**Branch:** `E6(CNN-residual-adapter)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position and outputs a residual for each subband. Its last layer starts at zero, so step 0 gives the frozen MedSAM mask. Only φ (75,840 values) is optimized, and φ is reset for every image. Mixer of this arm: 3 × 3 convolution + GELU: local context (8 neighbours). The learning rate is tuned on the BKAI training split (same sweep for every Stage II arm), and the chosen value is written into configs/arms/E6.yaml. Question: does this generated correction beat direct optimization (E4)?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E6 | E4 | CNN residual adapter | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (75,840) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E6 = cnn residual adapter; E4 = direct refinement with the same loss.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Mixer: 3 × 3 convolution + GELU: local context (8 neighbours). Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E6 vs E0

| Prompt | n | E6 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.51 | 96.52 | -0.01 | [-0.02, -0.01] | 1.3e-06 |
| lp0.2 | 200 | 90.48 | 90.30 | +0.18 | [+0.05, +0.36] | 0.96 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.01, +0.00] | 0.029 |
| sp0.1 | 200 | 72.14 | 71.44 | +0.70 | [+0.37, +1.05] | 2e-19 |
| sp0.2 | 200 | 38.74 | 38.68 | +0.06 | [-0.15, +0.28] | 0.0024 |

Mean over the five prompts: E6 78.90, E0 78.72, gain +0.19 points.

Legend: E6 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E6 vs E4t

| Prompt | n | E6 Dice | E4t Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.51 | 95.75 | +0.77 | [+0.54, +1.03] | 3e-17 |
| lp0.2 | 200 | 90.48 | 85.16 | +5.32 | [+3.94, +6.92] | 2.7e-22 |
| pp | 200 | 96.64 | 96.93 | -0.30 | [-0.42, -0.20] | 3.1e-18 |
| sp0.1 | 200 | 72.14 | 83.69 | -11.55 | [-12.63, -10.50] | 4.3e-34 |
| sp0.2 | 200 | 38.74 | 52.42 | -13.68 | [-14.65, -12.77] | 1.4e-34 |

Mean over the five prompts: E6 78.90, E4t 82.79, gain -3.89 points.

Legend: E6 = this arm; E4t = E4 with the tuned learning rate. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.327 | 3.216 | 11.060 | 0.001 | 0.003 | 3.624 | 3.358 | 3.000 | 0.000 | 0.020 | 0.023 | 0.023 | 0.029 | 0.272 | 75840 |
| lp0.2 | 83.060 | 12.018 | 40.583 | 0.007 | 0.012 | 2.228 | 19.419 | 3.202 | 0.000 | 0.023 | 0.024 | 0.025 | 0.030 | 0.288 | 75840 |
| pp | 93.569 | 2.944 | 9.174 | 0.001 | 0.002 | 5.441 | 1.074 | 3.000 | 0.000 | 0.020 | 0.023 | 0.024 | 0.029 | 0.277 | 75840 |
| sp0.1 | 57.139 | 29.372 | 61.747 | 0.019 | 0.020 | 42.816 | 0.064 | 4.303 | 0.001 | 0.034 | 0.033 | 0.034 | 0.040 | 0.363 | 75840 |
| sp0.2 | 24.474 | 61.044 | 98.877 | 0.037 | 0.037 | 75.518 | 0.017 | 6.330 | 0.003 | 0.043 | 0.043 | 0.045 | 0.052 | 0.514 | 75840 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      75.700 |            3.040 |       92.259 |    97.266 |       37.576 |
| 0.001 |      75.759 |            3.133 |       92.414 |    97.266 |       37.598 |
| 0.002 |      75.804 |            3.527 |       92.421 |    97.265 |       37.725 |
| 0.005 |      75.751 |            5.780 |       92.379 |    97.238 |       37.635 |

## Notes

- Learning rate 0.002, chosen by the sweep below. Baseline of Stage II: E4t.
