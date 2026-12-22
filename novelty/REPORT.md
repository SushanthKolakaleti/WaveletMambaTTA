# H1: spatial dependency hypothesis

**Updated:** 2026-12-22 09:01 IST
**Branch:** `H1(Spatial-dependency-hypothesis)`. A novelty check of the project's idea, not an E-series arm.

## Question

To correct the embedding at position i, does a refiner need information from other positions, beyond what MedSAM already put into z_i?

## Method

Per-image fitting cannot answer this: with the ground truth, any refiner can fit one image. So each refiner is trained once on many images and tested on images it has not seen.

1. Encode the 800 BKAI training images and the 200 test images with frozen MedSAM.
2. Train one refiner on training images 0–699 with the ground-truth loss: 10 epochs, 4 images per step, one random prompt per image.
3. Choose the learning rate from {3e-4, 1e-3, 3e-3} on validation images 700–799 (seed 0).
4. Train again with seeds 1 and 2 at that rate.
5. Test on the 200 test images with the five prompts. The refiner reads only the embedding; the box goes to the frozen decoder.

Equations:
- Refiner: U = 𝒲(Z⁰), Ũ = U + W_out · LN(mixer(W_in U)), Ẑ_i = ‖Z⁰_i‖ · 𝒲⁻¹(Ũ)_i / ‖𝒲⁻¹(Ũ)_i‖. 𝒲 is the Haar wavelet transform. LN is LayerNorm without parameters.
- Loss: L = BCE(P, G) + 1 − 2 Σ P G / (Σ P + Σ G), with P the decoder probability (256 × 256) and G the downsampled ground truth.
- Metric: Dice = 200 |M ∩ G| / (|M| + |G|) at native size.

| Arm ID | Baseline | What changed | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| frozen | — | no refiner | — | nothing | 0 | nothing |
| linear | frozen | position-wise linear mixer, hidden 36 (76,120 weights) | ground-truth mask | refiner weights | 10 epochs | trained weights, to all test images |
| cnn | frozen | 3 × 3 convolution mixer (75,840) | same | same | same | same |
| mamba_local | frozen | Mamba; each position is its own sequence of length 1 (76,448) | same | same | same | same |
| mamba | frozen | Mamba, four scan directions (76,448) | same | same | same | same |
| mamba_shuffled | frozen | mamba; positions permuted before the scans, new order for each image | same | same | same | same |

Legend:
- What each position can see: `linear` and `mamba_local` see only themselves; `cnn` sees its 3 × 3 neighbours; `mamba` sees all positions in spatial order; `mamba_shuffled` sees all positions in a random order.
- `mamba_local` and `mamba` have the same weights at the start. The only difference is the exchange between positions.

**Decision rule, fixed before the run:** H1 is supported if mamba − mamba_local lies above 0 (paired 95% bootstrap CI over images).

## Results (BKAI test, 200 images, 3 seeds)

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean Dice | Gain over frozen (78.72) |
|---|---|---|---|---|---|---|---|
| frozen | 96.64 | 96.52 | 90.30 | 71.44 | 38.68 | 78.72 | — |
| linear | 96.15 | 96.19 | 95.54 | 95.61 | 93.90 | 95.48 | +16.76 |
| cnn | 96.14 | 96.10 | 95.44 | 95.68 | 94.02 | 95.48 | +16.76 |
| mamba_local | 96.20 | 96.21 | 95.42 | 95.63 | 93.91 | 95.47 | +16.76 |
| mamba | 96.01 | 96.04 | 95.37 | 95.57 | 94.02 | 95.40 | +16.68 |
| mamba_shuffled | 96.02 | 96.03 | 95.33 | 95.60 | 93.96 | 95.39 | +16.67 |

| Comparison | Difference (Dice points) | 95% CI | Images where the first is better |
|---|---|---|---|
| mamba − mamba_local | −0.07 | [−0.17, +0.01] | 50.0% |
| mamba − mamba_shuffled | +0.01 | [−0.04, +0.06] | 59.5% |
| cnn − mamba_local | 0.00 | [−0.07, +0.07] | 54.5% |
| mamba − linear | −0.08 | [−0.18, +0.01] | 51.0% |

Legend: pp = perfect box; lpS = loose box (each side out by S × box size); spS = shrunk box (each side in by S × box size). Gain = arm Dice − frozen Dice, paired by image.

## Verdict

**H1 is not supported.** Access to other positions, in spatial order or not, adds nothing over a refiner that sees only z_i. Each z_i already holds the information needed to correct it. MedSAM's ViT encoder has already mixed in the context.

Side result: with the right training signal, a position-only refiner raises sp0.2 from 38.68 to 93.90. The embedding holds enough information. The signal is what is missing (see H2).

## Limits

- One dataset; training and test images come from the same source.
- The refiners are trained with labels. These scores are not comparable with the label-free E-series arms.

## Files

- `novelty/common.py`: the refiners and the shared adaptation loop (checked against stored E9 rows: equal stop steps, Dice difference 1.4e-14).
- `novelty/run_h1.py`: this experiment. `novelty/summarize.py`: the tables.
- `novelty/results/`: test_*.csv (one row per image, prompt and seed), tuning_*.csv, summary.csv, differences.csv.
