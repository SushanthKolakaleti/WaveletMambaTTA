# E0: Frozen MedSAM

**Updated:** 2026-12-14 10:04 IST  
**Branch:** `E0(Frozen-MedSAM)`  
**Data:** BKAI-IGH NeoPolyp test set (200 images), MedSAM ViT-B, prompts pp, lp0.1, lp0.2, sp0.1, sp0.2, seeds 0 (deterministic).

## What this experiment does

The box goes into MedSAM and the mask comes out. Nothing is optimized. This is the reference for every gain.

## Arm definition

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E0 | — | No adaptation | — | — | nothing | 0 | nothing |

Legend: E0 = frozen MedSAM ViT-B.

## Equations

P⁰ = D(E(x), E_p(b)); mask = P⁰ > 0.5.

Metrics: Dice = 2|M ∩ G|/(|M| + |G|) × 100; IoU = |M ∩ G|/|M ∪ G| × 100; ASD and HD95 = mean and 95th percentile of the symmetric surface distances (pixels); ECE = Σ_k |B_k|/N · |acc(B_k) − conf(B_k)| over 15 confidence bins; Brier = mean (P − G)²; FN% = 100 |G \ M|/|G|; FP% = 100 |M \ G|/|G|; dz_cos = mean_i (1 − cos(Ẑ_i, Z⁰_i)); d_s = ‖𝒲(Ẑ)^s − 𝒲(Z⁰)^s‖ / ‖𝒲(Z⁰)^s‖. Gain = arm Dice − baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap; p = Wilcoxon.

## Results: Dice

| Prompt | n | E0 Dice |
|---|---|---|
| lp0.1 | 200 | 96.52 |
| lp0.2 | 200 | 90.30 |
| pp | 200 | 96.64 |
| sp0.1 | 200 | 71.44 |
| sp0.2 | 200 | 38.68 |

Mean over the five prompts: 78.72.

Legend: pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size).

## Other metrics

| Prompt | iou | asd | hd95 | ece | brier | fn_pct | fp_pct | stop_step | dz_cos | d_LL | d_LH | d_HL | d_HH | seconds | trainable_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lp0.1 | 93.349 | 3.201 | 11.019 | 0.001 | 0.003 | 3.622 | 3.332 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 | 0 |
| lp0.2 | 82.809 | 12.186 | 40.783 | 0.007 | 0.012 | 2.242 | 19.979 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 | 0 |
| pp | 93.573 | 2.942 | 9.191 | 0.001 | 0.002 | 5.426 | 1.085 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.012 | 0 |
| sp0.1 | 56.282 | 30.029 | 62.204 | 0.019 | 0.021 | 43.670 | 0.068 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 | 0 |
| sp0.2 | 24.432 | 61.129 | 98.754 | 0.037 | 0.037 | 75.559 | 0.019 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 | 0 |

Legend: means over images (each image: mean over seeds). stop_step = adaptive stop step; seconds = time of one adaptation; trainable_params = number of optimized values.
