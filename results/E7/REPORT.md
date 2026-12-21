# E7: Low-rank residual adapter

**Updated:** 2026-12-14 10:05 IST  
**Branch:** `E7(Low-rank-residual-adapter)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position and outputs a residual for each subband. Its last layer starts at zero, so step 0 gives the frozen MedSAM mask. Only φ (75,776 values) is optimized, and φ is reset for every image. Mixer of this arm: no mixer: R = reshape(A Bᵀ), A ∈ ℝ^{1024×37}, B ∈ ℝ^{1024×37} (B = 0 at start), input-independent. The learning rate is tuned on the BKAI training split (same sweep for every Stage II arm), and the chosen value is written into configs/arms/E7.yaml. Question: does this generated correction beat direct optimization (E4)?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E7 | E4 | Low-rank residual adapter | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (75,776) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E7 = low-rank residual adapter; E4 = direct refinement with the same loss.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Mixer: no mixer: R = reshape(A Bᵀ), A ∈ ℝ^{1024×37}, B ∈ ℝ^{1024×37} (B = 0 at start), input-independent. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E7 vs E0

| Prompt | n | E7 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.28 | 96.52 | -0.25 | [-0.36, -0.15] | 3.2e-12 |
| lp0.2 | 200 | 89.37 | 90.30 | -0.93 | [-1.57, -0.34] | 2.4e-09 |
| pp | 200 | 96.81 | 96.64 | +0.17 | [+0.09, +0.27] | 1.6e-20 |
| sp0.1 | 200 | 78.32 | 71.44 | +6.88 | [+6.20, +7.59] | 9.1e-33 |
| sp0.2 | 200 | 43.36 | 38.68 | +4.68 | [+4.22, +5.17] | 3.4e-32 |

Mean over the five prompts: E7 80.83, E0 78.72, gain +2.11 points.

Legend: E7 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E7 vs E4t

| Prompt | n | E7 Dice | E4t Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.28 | 95.75 | +0.53 | [+0.35, +0.75] | 1.4e-18 |
| lp0.2 | 200 | 89.37 | 85.16 | +4.21 | [+2.98, +5.66] | 5e-25 |
| pp | 200 | 96.81 | 96.93 | -0.12 | [-0.17, -0.08] | 1.9e-13 |
| sp0.1 | 200 | 78.32 | 83.69 | -5.37 | [-6.16, -4.67] | 4.6e-34 |
| sp0.2 | 200 | 43.36 | 52.42 | -9.06 | [-9.97, -8.21] | 1.6e-34 |

Mean over the five prompts: E7 80.83, E4t 82.79, gain -1.96 points.

Legend: E7 = this arm; E4t = E4 with the tuned learning rate. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.913 | 3.551 | 12.579 | 0.002 | 0.003 | 3.408 | 4.124 | 3.217 | 0.001 | 0.041 | 0.063 | 0.064 | 0.074 | 0.245 | 75776 |
| lp0.2 | 81.445 | 14.443 | 45.102 | 0.015 | 0.018 | 2.102 | 23.238 | 4.888 | 0.002 | 0.053 | 0.068 | 0.069 | 0.081 | 0.359 | 75776 |
| pp | 93.874 | 2.754 | 8.491 | 0.001 | 0.002 | 4.956 | 1.265 | 3.125 | 0.001 | 0.040 | 0.062 | 0.063 | 0.073 | 0.242 | 75776 |
| sp0.1 | 64.956 | 23.659 | 54.590 | 0.017 | 0.018 | 34.969 | 0.102 | 8.575 | 0.004 | 0.081 | 0.082 | 0.083 | 0.096 | 0.596 | 75776 |
| sp0.2 | 28.207 | 56.883 | 94.281 | 0.036 | 0.036 | 71.782 | 0.023 | 11.952 | 0.007 | 0.103 | 0.103 | 0.105 | 0.117 | 0.855 | 75776 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      76.128 |            3.693 |       92.328 |    97.287 |       38.768 |
| 0.001 |      76.466 |            4.380 |       92.287 |    97.303 |       39.808 |
| 0.002 |      76.766 |            4.620 |       92.177 |    97.321 |       40.800 |
| 0.005 |      76.999 |            5.920 |       91.676 |    97.341 |       41.979 |

## Notes

- Learning rate 0.005, chosen by the sweep below. Baseline of Stage II: E4t.
