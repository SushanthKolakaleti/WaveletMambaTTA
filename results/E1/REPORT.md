# E1: CEB-MedSAM (spatial KL + spatial DCR + entropy)

**Updated:** 2026-12-14 10:04 IST  
**Branch:** `E1(CEB-MedSAM-spatial-KL-DCR)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0, 1, 2.

## What this experiment does

The variable is the embedding Z itself (1,048,576 values), initialized at Z⁰ = E(x). Compression pulls the direction of each position toward the direction of the augmented embedding Z′ = E(x′) at the same position. Dense contrastive refinement asks a vMF sample of each position to match the same position of Z′ better than all other positions. The foreground entropy term sharpens the confident foreground. This is the conference method (CBES of LatentCompression E12). The run also checks that this repository reproduces it.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E1 | E0 | CEB-MedSAM | β L_KL + L_DCR + λ L_EM | μ_b = Z′/‖Z′‖, 4096 positions | Z (1,048,576 values) | adaptive, ≤ 100 | nothing |

Legend: E1 = CEB-MedSAM; E0 = frozen MedSAM; Target = fixed backward vMF directions.

## Equations

L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}), with μ_{e,i} = Z̃_i/‖Z̃_i‖, μ_{b,i} = Z′_i/‖Z′_i‖, κ_e = 1024, κ_b = 10, A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). L_DCR = −mean_i log[exp(κ_b z_i^⊤ μ_{b,i}) / Σ_j exp(κ_b z_i^⊤ μ_{b,j})], z_i ~ vMF(μ_{e,i}, κ_e). L_EM = −Σ_{p: P_p ≥ 0.95} P_p log P_p, λ = 10⁻⁴. Decoded embedding Ẑ_i = ‖Z⁰_i‖ Z̃_i/‖Z̃_i‖; P = D(Ẑ, E_p(b)). β = 1. Adam lr 2 × 10⁻³. Stop: IoU(M^t, M^{t−1}) ≥ 0.99 three times in a row, or 100 steps.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice against each baseline

### E1 vs E0

| Prompt | n | E1 Dice | E0 Dice | Gain (points) | 95% CI | p |
|---|---|---|---|---|---|---|
| lp0.1 | 200 | 96.17 | 96.52 | -0.35 | [-0.51, -0.22] | 9.2e-11 |
| lp0.2 | 200 | 88.93 | 90.30 | -1.37 | [-2.02, -0.71] | 2.5e-09 |
| pp | 200 | 96.88 | 96.64 | +0.24 | [+0.16, +0.35] | 8.5e-23 |
| sp0.1 | 200 | 80.15 | 71.44 | +8.71 | [+7.84, +9.64] | 8.7e-33 |
| sp0.2 | 200 | 47.50 | 38.68 | +8.82 | [+8.08, +9.57] | 1.8e-33 |

Mean over the five prompts: E1 81.93, E0 78.72, gain +3.21 points.

Legend: E1 = this arm; E0 = frozen MedSAM, no adaptation. pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 92.723 | 3.685 | 13.030 | 0.002 | 0.003 | 3.246 | 4.542 | 3.352 | 0.001 | 0.033 | 0.072 | 0.076 | 0.096 | 0.157 | 1048576 |
| lp0.2 | 80.711 | 14.268 | 45.635 | 0.013 | 0.016 | 1.996 | 24.127 | 5.700 | 0.003 | 0.052 | 0.106 | 0.110 | 0.136 | 0.256 | 1048576 |
| pp | 94.005 | 2.680 | 8.299 | 0.001 | 0.002 | 4.726 | 1.371 | 3.162 | 0.001 | 0.031 | 0.069 | 0.072 | 0.092 | 0.151 | 1048576 |
| sp0.1 | 67.436 | 22.353 | 53.012 | 0.017 | 0.018 | 32.453 | 0.147 | 10.058 | 0.006 | 0.088 | 0.169 | 0.175 | 0.210 | 0.440 | 1048576 |
| sp0.2 | 31.699 | 53.802 | 90.664 | 0.036 | 0.036 | 68.283 | 0.036 | 15.372 | 0.011 | 0.124 | 0.227 | 0.234 | 0.278 | 0.670 | 1048576 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.

## Reproduction gate: this E1 vs the stored conference CBES rows

| prompt   |   n |   dice |   dice_stored |   max_abs_diff |   same_stop_pct |
|:---------|----:|-------:|--------------:|---------------:|----------------:|
| lp0.1    | 600 | 96.172 |        96.172 |          0.000 |         100.000 |
| lp0.2    | 600 | 88.929 |        88.929 |          0.000 |         100.000 |
| pp       | 600 | 96.881 |        96.881 |          0.000 |         100.000 |
| sp0.1    | 600 | 80.150 |        80.150 |          0.000 |         100.000 |
| sp0.2    | 600 | 47.504 |        47.504 |          0.000 |         100.000 |

## Notes

- The reproduction gate compares every (image, prompt, seed) with LatentCompression E12 (method CBES).
