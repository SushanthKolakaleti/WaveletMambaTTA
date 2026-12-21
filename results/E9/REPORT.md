# E9: Multidirectional Mamba

**Updated:** 2026-12-14 10:41 IST  
**Branch:** `E9(Multidirectional-Mamba)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position and outputs a residual for each subband. Its last layer starts at zero, so step 0 gives the frozen MedSAM mask. Only φ (76,448 values) is optimized, and φ is reset for every image. Mixer of this arm: one Mamba block shared over 4 scans (rows ±, columns ±), outputs restored and averaged: context from every side. The learning rate is tuned on the BKAI training split (same sweep for every Stage II arm), and the chosen value is written into configs/arms/E9.yaml. Question: does this generated correction beat direct optimization (E4)?

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E9 | E4 | Multidirectional Mamba | β L_WKL + L_WDCR + λ L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend: E9 = multidirectional mamba; E4 = direct refinement with the same loss.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). Subband terms: {U^s} = 𝒲(Z̃), {V^s} = 𝒲(Z′), s ∈ {LL, LH, HL, HH}, M = 32 × 32 positions each. L_KL^s and L_DCR^s are L_KL and L_DCR computed over the M positions of subband s (negatives only from the same subband); L_WKL = Σ_s w_s L_KL^s, L_WDCR = Σ_s w_s L_DCR^s, w_s = ¼. Module: F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024, Q_i = W_in F_i + b_in ∈ ℝ^32, Y = mixer(Q), R_i^s = W_out^s Y_i + b_out^s (W_out = 0 at start), Ũ^s = U^s + R^s, Z̃ = 𝒲⁻¹(Ũ). Only φ is optimized (Adam), reset for each image. Mixer: one Mamba block shared over 4 scans (rows ±, columns ±), outputs restored and averaged: context from every side. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E9 vs E0

| Prompt | n | E9 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 96.52 | -0.01 | [-0.01, -0.00] | 2.5e-05 |
| lp0.2 | 200 | 90.38 | 90.30 | +0.08 | [+0.01, +0.20] | 0.29 |
| pp | 200 | 96.64 | 96.64 | -0.00 | [-0.01, -0.00] | 0.0073 |
| sp0.1 | 200 | 71.57 | 71.44 | +0.14 | [-0.08, +0.35] | 1.9e-09 |
| sp0.2 | 200 | 38.57 | 38.68 | -0.11 | [-0.19, -0.05] | 0.015 |

Mean over the five prompts: E9 78.73, E0 78.72, gain +0.02 points.

Legend: E9 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

### E9 vs E4t

| Prompt | n | E9 Dice | E4t Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.52 | 95.75 | +0.77 | [+0.54, +1.04] | 4.3e-17 |
| lp0.2 | 200 | 90.38 | 85.16 | +5.22 | [+3.81, +6.83] | 1e-21 |
| pp | 200 | 96.64 | 96.93 | -0.30 | [-0.42, -0.20] | 3.6e-18 |
| sp0.1 | 200 | 71.57 | 83.69 | -12.12 | [-13.24, -11.04] | 4.1e-34 |
| sp0.2 | 200 | 38.57 | 52.42 | -13.86 | [-14.82, -12.93] | 1.6e-34 |

Mean over the five prompts: E9 78.73, E4t 82.79, gain -4.06 points.

Legend: E9 = this arm; E4t = E4 with the tuned learning rate. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.336 | 3.213 | 11.048 | 0.001 | 0.003 | 3.627 | 3.343 | 3.000 | 0.000 | 0.019 | 0.024 | 0.024 | 0.021 | 0.952 | 76448 |
| lp0.2 | 82.923 | 12.110 | 40.833 | 0.007 | 0.012 | 2.230 | 19.754 | 3.088 | 0.000 | 0.019 | 0.024 | 0.025 | 0.021 | 0.981 | 76448 |
| pp | 93.566 | 2.946 | 9.188 | 0.001 | 0.002 | 5.444 | 1.074 | 3.000 | 0.000 | 0.019 | 0.024 | 0.024 | 0.021 | 0.964 | 76448 |
| sp0.1 | 56.441 | 29.816 | 61.985 | 0.019 | 0.020 | 43.513 | 0.064 | 3.427 | 0.000 | 0.021 | 0.025 | 0.025 | 0.023 | 1.072 | 76448 |
| sp0.2 | 24.337 | 61.144 | 98.776 | 0.037 | 0.037 | 75.654 | 0.018 | 3.723 | 0.000 | 0.022 | 0.025 | 0.026 | 0.025 | 1.137 | 76448 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Learning-rate sweep (BKAI training split, first 50 images, pp / lp0.2 / sp0.2, seed 0)

|    lr |   mean_dice |   mean_stop_step |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |
|------:|------------:|-----------------:|-------------:|----------:|-------------:|
| 0.001 |      75.694 |            3.000 |       92.254 |    97.266 |       37.561 |
| 0.001 |      75.685 |            3.040 |       92.262 |    97.264 |       37.528 |
| 0.002 |      75.705 |            3.213 |       92.390 |    97.263 |       37.462 |
| 0.005 |      75.618 |            4.000 |       92.296 |    97.258 |       37.300 |

## Fixed-step check (no early stop; BKAI training split, first 50 images, seed 0)

|   checkpoint |   dice_lp0.2 |   dice_pp |   dice_sp0.2 |   dz_cos_lp0.2 |   dz_cos_pp |   dz_cos_sp0.2 |
|-------------:|-------------:|----------:|-------------:|---------------:|------------:|---------------:|
|       10.000 |       92.361 |    97.263 |       37.596 |          0.031 |       0.031 |          0.031 |
|       25.000 |       92.576 |    97.201 |       37.557 |          0.031 |       0.031 |          0.031 |
|       50.000 |       92.817 |    97.209 |       38.361 |          0.031 |       0.031 |          0.031 |
|      100.000 |       92.047 |    97.229 |       40.349 |          0.031 |       0.031 |          0.031 |

## Notes

- Learning rate 0.002, chosen by the sweep below. Baseline of Stage II: E4t.
