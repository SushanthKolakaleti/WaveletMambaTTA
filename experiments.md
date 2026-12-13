# Experiments

**Updated:** 2026-12-13 14:35 IST

Arm IDs follow the deck (Stage I–III, E0–E18). They do not follow the IDs of `../LatentCompression/experiments.md`.
E1 is the journal name for CBES, the method arm of LatentCompression E12 (the conference method).

## Arm registry

| Arm ID | Baseline | What changed | Compression | Contrastive | Segmentation term | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|---|---|
| E0 | — | No adaptation | — | — | — | — | nothing | 0 | nothing |
| E1 | E0 | CEB-MedSAM | spatial KL | spatial DCR | L_EM | μ_b from Z′, all 4096 positions | Z (1,048,576 values) | adaptive, ≤ 100 | nothing |
| E1w | E1 | Variable is U, not Z | spatial KL | spatial DCR | L_EM | as E1 | U (1,048,576 values) | adaptive, ≤ 100 | nothing |
| E2 | E1w | KL in subbands | wavelet KL | spatial DCR | L_EM | KL: μ_b^s from V^s; DCR: μ_b from Z′ | U | adaptive, ≤ 100 | nothing |
| E3 | E1w | DCR in subbands | spatial KL | wavelet DCR | L_EM | KL: μ_b from Z′; DCR: μ_b^s from V^s | U | adaptive, ≤ 100 | nothing |
| E4 | E1w | Both terms in subbands | wavelet KL | wavelet DCR | L_EM | μ_b^s from V^s, 4 × 1024 positions | U | adaptive, ≤ 100 | nothing |
| E5 | E4 | Linear adapter | wavelet KL | wavelet DCR | L_EM | as E4 | φ (67,648) | adaptive, ≤ 100 | nothing (φ reset) |
| E6 | E4 | CNN adapter | wavelet KL | wavelet DCR | L_EM | as E4 | φ (75,840) | adaptive, ≤ 100 | nothing (φ reset) |
| E7 | E4 | Low-rank adapter | wavelet KL | wavelet DCR | L_EM | as E4 | φ (75,776) | adaptive, ≤ 100 | nothing (φ reset) |
| E8 | E4 | Mamba, 1 scan | wavelet KL | wavelet DCR | L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset) |
| E9 | E4 | Mamba, 4 scans | wavelet KL | wavelet DCR | L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset) |
| E10–E13 | E9 | Correction to LL / LH / HL / HH only | wavelet KL | wavelet DCR | L_EM | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset) |
| E14 | E9 | Same configuration as E9 (reuse E9 results) | — | — | — | — | — | — | — |
| E15 | E9 | Reliability-weighted KL | wavelet KL, weights r^s | wavelet DCR | L_EM | as E4 | φ | adaptive, ≤ 100 | nothing (φ reset) |
| E16 | E9 | Reliability-weighted DCR | wavelet KL | wavelet DCR, weights r^s | L_EM | as E4 | φ | adaptive, ≤ 100 | nothing (φ reset) |
| E17 | E9 | L_RSEG replaces L_EM | wavelet KL | wavelet DCR | L_RSEG | as E4; seg.: 𝒞_F, 𝒞_B from P⁰ and P′ | φ | adaptive, ≤ 100 | nothing (φ reset) |
| E18 | E9 | Complete framework | wavelet KL, weights r^s | wavelet DCR, weights r^s | L_RSEG | as E17 | φ | adaptive, ≤ 100 | nothing (φ reset) |

Legend:
- **E0**: frozen MedSAM, no test-time adaptation.
- **E1**: CEB-MedSAM. The embedding Z is optimized directly with spatial KL + spatial DCR + foreground entropy.
- **E1w**: control arm. It has the E1 objective, but the variables are the Haar coefficients U. Suffix **w** = wavelet variable.
- **E2, E3, E4**: direct wavelet refinement (variable U). E2 moves the KL term into the subbands, E3 moves the DCR term, and E4 moves both.
- **E5–E9**: module-based refinement. A zero-initialized refiner g_φ adds residuals to the subbands, and only φ is optimized. The refiner is a linear map (E5), a 3×3 convolution (E6), a low-rank matrix (E7), a 1-scan Mamba (E8) or a 4-scan Mamba (E9).
- **E10–E13**: E9 with a correction to one subband only (E10 LL, E11 LH, E12 HL, E13 HH).
- **E15, E16**: E9 with reliability weights r_i^s on the subband KL (E15) or on the subband DCR (E16).
- **E17**: E9 with the reliable segmentation loss in place of the entropy term.
- **E18**: E15 + E16 + E17 together.
- **spatial KL / DCR**: the CEB terms over the 64 × 64 positions of Z. **wavelet KL / DCR**: the same terms in each subband (32 × 32 positions), averaged with w_s = ¼.
- **L_EM**: foreground entropy, λ = 10⁻⁴. **L_RSEG**: reliable foreground/background loss, λ_R not tuned yet.
- **Target**: the fixed backward vMF directions that the terms pull toward. **Steps**: adaptive stop (IoU ≥ 0.99 three times) or 100.

## Journal (newest first)

### 2026-12-13 14:35 IST — Prerequisite checks (not an experiment)

Setup: MedSAM ViT-B, first BKAI test image, `experiments/check_setup.py`. Unit tests: 58 passed (`tests/`).

| Check (implementation order) | Result |
|---|---|
| Step 3: max ∣𝒲⁻¹(𝒲(Z⁰)) − Z⁰∣ on a real embedding | 1.2 × 10⁻⁷ (max ∣Z⁰∣ = 0.97) |
| Step 7: mask IoU with frozen MedSAM before adaptation, all 20 arms | 1.0000 for every arm; max probability difference ≤ 1.3 × 10⁻⁵ |
| Step 1: E1 against the stored CBES rows of LatentCompression E12, BKAI, pp, seed 0, first 3 images | Same Dice to 3 decimals (94.889, 95.126, 95.029) and same stop step (3) on all 3 |

Cost per adaptation step on one BKAI image (20 fixed steps, `experiments/efficiency.py`):

| Arm | Trainable parameters | ms / step | Peak GPU memory (MB) |
|---|---|---|---|
| E1 | 1,048,576 | 71.4 | 631 |
| E4 | 1,048,576 | 81.9 | 537 |
| E5 | 67,648 | 62.0 | 534 |
| E6 | 75,840 | 62.7 | 535 |
| E7 | 75,776 | 46.6 | 529 |
| E8 | 76,448 | 60.5 | 624 |
| E9 | 76,448 | 65.1 | 898 |
| E18 | 76,448 | 117.1 | 899 |

Legend: arms as in the registry above. E18 ran with λ_R = 1 as a placeholder, only to measure cost.
The GPU is shared with another process, so the times are indicative.
