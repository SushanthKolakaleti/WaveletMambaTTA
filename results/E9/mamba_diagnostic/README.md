# Diagnostic: why the Mamba refiner (E9) does not raise Dice

**Updated:** 2026-12-21 11:16 IST

## Setup

- Data: first 20 images of the BKAI training split, clean images, one seed (0).
- Prompt: sp0.2. Each side of the perfect box moves in by 20% of the box size.
- Steps: 100 fixed steps, no early stop.
- E0 is frozen MedSAM. Its Dice on these images is 39.42. It is the baseline of every gain below.
- "Label-free" uses the E9 losses: wavelet KL + wavelet DCR + foreground entropy.
- "Ground truth" uses BCE + Dice loss on the true mask. It is a diagnostic only, not a method.

| Variable (`var`) | Matching arm | What changed | Target | What updates | lr | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| `Z` | E4t: E4 (wavelet KL and DCR) with tuned lr | Direct change of the embedding | Second-view subbands | Z | 5e-3 | 100 | nothing |
| `lowrank` | E7: low-rank correction, rank 37 | Correction A·Bᵀ | Same | A, B | 5e-3 | 100 | nothing |
| `linear` | E5: linear residual refiner | Linear mixer | Same | refiner φ | 5e-3 | 100 | nothing |
| `mamba` | E9: four-direction Mamba refiner | Mamba mixer | Same | φ | 2e-3 | 100 | nothing |
| `mamba_ln` | none (new) | E9 + layer normalization of the Mamba output h, before the output projection | Same | φ | 2e-3 | 100 | nothing |

## Results

Gain is in Dice points over E0, with the standard error over images.

| Variable | Dice, label-free | Gain | Dice, ground truth | KL at step 100 (start 0.143) | DCR at step 100 (start 1.638) | Change at step 3 (1 − cos) | Change at step 100 |
|---|---|---|---|---|---|---|---|
| `Z` | 59.06 | +19.64 ± 1.76 | 98.01 | 0.102 | 1.348 | 0.0021 | 0.040 |
| `lowrank` | 47.64 | +8.22 ± 0.66 | not run | 0.152 | 1.396 | 0.0009 | 0.034 |
| `mamba_ln` | 44.51 | +5.09 ± 0.60 | not run | 0.204 | 1.416 | 0.0034 | 0.033 |
| `linear` | 44.01 | +4.59 ± 0.59 | not run | 0.203 | 1.412 | 0.0010 | 0.033 |
| `mamba` | 42.50 | +3.07 ± 0.66 | 97.96 | 0.200 | 1.424 | 0.0002 | 0.031 |

## Findings

1. The refiner can represent the correction. With the ground truth it reaches 97.96.
2. The Mamba output h is weak at the start. Its mean norm is 0.013. The linear refiner has 0.63.
3. Normalizing h adds 2.0 points over `mamba`, and helps on 18 of 20 images.
4. The label-free loss falls about half as much through Mamba as with `Z`.
5. The Mamba scan shows no benefit here. `mamba_ln` is about equal to `linear`.
6. The shared part of the change (its mean over all positions) does not explain the failure. Removing it adds only 0.9 points to `mamba`.

## Limits

One prompt type, one seed and 20 images. Learning rates differ between variables because each uses its tuned value.
Repeat on the full set before using these numbers in a paper.

## Files

- `diag.py`: runs the test.
- `results.csv`: one row per image, loss type (`mode`: self = label-free, oracle = ground truth) and variable.
- `agg.py`: prints the means and gains from `results.csv`.
