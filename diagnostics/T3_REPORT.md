# T3: do the label-free loss terms point toward the needed correction?

**Updated:** 2026-12-25 10:55 IST
**Branch:** `T3(Loss-direction-analysis)`. A diagnostic test, not a method arm.

## Why this test

T1 showed that the refiner can carry a correction. T2 showed that the frozen decoder can give the correct mask from
some embedding, for every box. The remaining link is the objective: do the label-free terms (KL, DCR, EM, RSEG)
push the embedding toward that correction? T3 measures the direction of each term and the conflicts between terms.

## Setup

- Data: the T2 cases (BKAI training images 0–49, 5 prompts, seed 0; 250 cases). Second view: seed 0.
- All gradients at Z = Z⁰, with respect to Z. Script: `t3_loss_directions.py`. Rows: `results/t3_*.csv`.
  Summaries: `results/t3_summary.csv`, `t3_by_prompt.csv`, `t3_pairs.csv`.

| Term | Definition | Weight in its objective |
|---|---|---|
| kl_s, dcr_s | spatial vMF KL and DCR toward the second view (E1) | 1, 1 |
| kl_w, dcr_w | the same inside each Haar subband, w_s = ¼ (E4) | 1, 1 |
| em | foreground entropy, −Σ_{P≥0.95} P log P | 10⁻⁴ |
| rseg | reliable segmentation loss (E17, E18) | 3 |
| E1 | kl_s + dcr_s + 10⁻⁴ em | — |
| E4 | kl_w + dcr_w + 10⁻⁴ em | — |
| E18 | reliability-weighted kl_w + dcr_w + 3 rseg | — |
| gt | BCE + Dice on the ground truth (reference) | — |
| oracle | g = −(Z* − Z⁰), Z* = the T2 oracle_kn embedding (reference) | — |

Equations (g = gradient of the term; gradient descent moves along −g):
- cos_o = cos(−g, Z* − Z⁰): agreement with the oracle correction. cos_gt = cos(g, g_gt).
- First-order step: Z_s = Z⁰ − η g with η = 0.02‖Z⁰‖/‖g‖ (the same 2% step for every term). dP = P(Z_s) − P⁰.
  dP_fn, dP_fp, dP_tp = mean dP over missed pixels (G ∧ ¬M⁰), extra pixels (M⁰ ∧ ¬G), correct foreground (G ∧ M⁰).
  Recovery wants dP_fn > 0, dP_fp < 0, dP_tp ≥ 0.
- Conflict: cos(g_a, g_b) between two terms.

Decision rule (fixed before the run): a term gives a useful direction if cos_o > 0 in ≥ 60% of cases and its step
raises P more on missed pixels than on extra pixels (dP_fn > dP_fp).

## Results

| Term | Gradient norm (median) | cos_o | Cases with cos_o > 0 | cos_gt | dP_fn | dP_fp | dP_tp | Rule |
|---|---|---|---|---|---|---|---|---|
| gt | 0.148 | +0.109 | 100% | 1 | +0.139 | −0.186 | −0.016 | reference |
| oracle | 31.7 | 1 | 100% | +0.109 | +0.027 | −0.070 | +0.014 | reference |
| E1 | 0.030 | −0.036 | 5% | +0.016 | +0.018 | +0.026 | +0.021 | fails |
| kl_s | 0.006 | −0.001 | 44% | 0.000 | 0.000 | 0.000 | 0.000 | fails |
| dcr_s | 0.029 | −0.039 | 6% | 0.000 | −0.003 | −0.002 | −0.001 | fails |
| em | 18.2 | +0.042 | 70% | +0.210 | +0.151 | +0.140 | +0.016 | fails (dP_fn ≈ dP_fp) |
| E4 | 0.078 | −0.003 | 11% | +0.008 | +0.010 | +0.014 | +0.015 | fails |
| kl_w | 0.047 | 0.000 | 42% | 0.000 | 0.000 | 0.000 | −0.001 | fails |
| dcr_w | 0.046 | −0.006 | 6% | 0.000 | 0.000 | −0.001 | 0.000 | fails |
| rseg | 0.011 | +0.055 | 75% | +0.280 | +0.103 | +0.087 | +0.013 | fails (dP_fn ≈ dP_fp) |
| E18 | 0.116 | +0.012 | 69% | +0.137 | +0.054 | +0.048 | +0.012 | fails (dP_fn ≈ dP_fp) |

cos_o by prompt:

| Term | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 |
|---|---|---|---|---|---|
| E1 | −0.040 | −0.028 | −0.020 | −0.040 | −0.051 |
| em | +0.131 | +0.069 | −0.001 | +0.015 | −0.002 |
| rseg | +0.130 | +0.097 | +0.038 | +0.013 | −0.002 |
| E18 | +0.024 | +0.017 | +0.012 | +0.011 | −0.003 |

Conflicts between terms (mean cos of gradients): kl_s|dcr_s +0.12, kl_w|dcr_w +0.41, dcr_s|em 0.00, kl_s|em 0.00,
dcr_w|rseg 0.00.

Legend: terms as in the setup table. On sp0.2 the frozen mask has almost no extra pixels (median 0), so dP_fp there
rests on few cases.

## Verdict

**No label-free term gives a useful direction. The objective is the broken link.**
1. The alignment terms (KL, DCR, spatial or wavelet) are blind to the mask. Their gradients are orthogonal to the
   ground-truth gradient (cos_gt = 0.000), and a 2% step along them changes P by less than 0.003. Their values do not
   depend on the box: kl_s|dcr_s has the same cosine for every prompt.
2. DCR points slightly away from the oracle correction in 94% of cases (cos_o −0.039), and it dominates the E1
   gradient (0.029 of 0.030). E1 and E4 therefore point away from the correction.
3. Only the decoder-side terms (em, rseg) move the mask. They raise P on missed pixels and on extra pixels by about
   the same amount (em: +0.151 and +0.140). They grow the mask; they do not find the missed region.
4. On sp0.2, the case with the largest error, em, rseg and E18 are orthogonal to the oracle (cos_o −0.002 to −0.003),
   and E1 points away from it (−0.051).
5. The terms do not conflict: KL and DCR agree (+0.12, +0.41), and the alignment terms are orthogonal to em and rseg.
   The problem is missing information, not opposing terms.

Next: T4 tests whether the refiner learns the correction when it gets a correct (supervised) signal, and T5 designs a
term that separates missed foreground from true background.

## Limits

Gradients at Z⁰ only (the first step), one seed, 50 training images. E1 still gains on shrunk boxes over many steps;
the first-step direction does not show that path.
