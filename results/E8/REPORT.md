# E8: Unidirectional Mamba

**Updated:** 2026-12-14 10:05 IST  
**Branch:** `E8(Unidirectional-Mamba)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position and outputs a residual for each subband. Its last layer starts at zero, so step 0 gives the frozen MedSAM mask. Only φ (76,448 values) is optimized, and φ is reset for every image. Mixer of this arm: one Mamba block, row-major forward scan: context from earlier positions. The learning rate is tuned on the BKAI training split (same sweep for every Stage II arm), and the chosen value is written into configs/arms/E8.yaml. Question: does this generated correction beat direct optimization (E4)?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E8 | E4 | Unidirectional Mamba | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E8 = unidirectional mamba; E4 = direct refinement with the same loss.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Mixer: one Mamba block, row-major forward scan: context from earlier positions. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E8 vs E0

| Prompt | n | E8 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | -0.00 | [-0.00, -0.00] | 0.015 |
| lp0.2 | 200 | 90.31 | 90.30 | +0.01 | [+0.00, +0.02] | 0.29 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.00, +0.00] | 0.69 |
| sp0.1 | 200 | 71.47 | 71.44 | +0.04 | [+0.02, +0.05] | 2.6e-10 |
| sp0.2 | 200 | 38.67 | 38.68 | -0.01 | [-0.02, +0.00] | 0.54 |

Mean over the five prompts: E8 78.72, E0 78.72, gain +0.01 points.

Legend: E8 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E8 vs E4t

| Prompt | n | E8 Dice | E4t Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 95.75 | +0.78 | [+0.54, +1.04] | 3e-17 |
| lp0.2 | 200 | 90.31 | 85.16 | +5.15 | [+3.73, +6.76] | 6.3e-21 |
| pp | 200 | 96.64 | 96.93 | -0.29 | [-0.42, -0.20] | 4.3e-18 |
| sp0.1 | 200 | 71.47 | 83.69 | -12.22 | [-13.35, -11.14] | 1.3e-33 |
| sp0.2 | 200 | 38.67 | 52.42 | -13.75 | [-14.70, -12.86] | 1.6e-34 |

Mean over the five prompts: E8 78.72, E4t 82.79, gain -4.07 points.

Legend: E8 = this arm; E4t = E4 with the tuned learning rate. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.345 | 3.206 | 11.034 | 0.001 | 0.003 | 3.623 | 3.337 | 3.000 | 0.000 | 0.005 | 0.016 | 0.017 | 0.012 | 0.307 | 76448 |
| lp0.2 | 82.824 | 12.181 | 40.743 | 0.007 | 0.012 | 2.234 | 19.955 | 3.000 | 0.000 | 0.005 | 0.016 | 0.017 | 0.012 | 0.309 | 76448 |
| pp | 93.573 | 2.942 | 9.191 | 0.001 | 0.002 | 5.429 | 1.083 | 3.000 | 0.000 | 0.005 | 0.016 | 0.017 | 0.012 | 0.310 | 76448 |
| sp0.1 | 56.323 | 29.987 | 62.113 | 0.019 | 0.021 | 43.630 | 0.066 | 3.000 | 0.000 | 0.005 | 0.016 | 0.017 | 0.012 | 0.307 | 76448 |
| sp0.2 | 24.423 | 61.125 | 98.778 | 0.037 | 0.037 | 75.568 | 0.018 | 3.012 | 0.000 | 0.005 | 0.016 | 0.017 | 0.012 | 0.311 | 76448 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      75.694 |            3.000 |       92.254 |    97.266 |       37.561 |
| 0.001 |      75.685 |            3.040 |       92.262 |    97.264 |       37.528 |
| 0.002 |      75.668 |            3.147 |       92.281 |    97.263 |       37.460 |
| 0.005 |      75.601 |            3.807 |       92.297 |    97.258 |       37.248 |

## Fixed-step check (no early stop; BKAI training split, first 50 images, seed 0)

|   checkpoint |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |   dz_cos_lp0.2 |   dz_cos_pp |   dz_cos_sp0.2 |
|-------------:|-------------:|----------:|-------------:|---------------:|------------:|---------------:|
|       10.000 |       92.279 |    97.265 |       37.534 |          0.029 |       0.029 |          0.029 |
|       25.000 |       92.443 |    97.255 |       37.445 |          0.029 |       0.029 |          0.029 |
|       50.000 |       93.170 |    97.217 |       37.297 |          0.029 |       0.029 |          0.029 |
|      100.000 |       93.059 |    97.234 |       37.850 |          0.029 |       0.029 |          0.029 |

## Notes

- Learning rate 0.0005, chosen by the sweep below. Baseline of Stage II: E4t.
