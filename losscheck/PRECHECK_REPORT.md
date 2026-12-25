# Pre-checks of the corrective-loss candidates (Experiments 1 and 2, gradient check)

**Updated:** 2026-12-22 10:31 IST
**Branch:** `L(Corrective-loss-candidates)`. Not an E-series arm. Only the pre-checks have run; the weight sweep and the test runs have not.

## Setup

- BKAI training images 0–99 (no test images), prompts pp, lp0.1, lp0.2, sp0.1, sp0.2: 500 cases. Ground truth is used only to score.
- Frozen MedSAM gives the reference mask M⁰ for each case.
- View families, each compared with M⁰:
  - **photometric**: the current second view of the project (3 seeds), same box.
  - **A_prompt**: 8 changed boxes. box0, box1 = each side in by 10%, 5% of the box size; box3, box4 = out by 5%, 10%; box5–box8 = shifted by 5% right, left, down, up.
  - **B_geometric**: horizontal flip, vertical flip, both flips, 1.25× zoom-out; each mask mapped back to the original image.
- Consensus targets: A = mean of the 9 box masks (8 + the given box); B = mean of the 5 view masks (4 + the original); D = mean of all 13, kept only where ≥ 0.9 (foreground) or ≤ 0.1 (background).

Equations:
- shared FP = |FP⁰ ∩ FPₖ| / |FP⁰|; shared FN = |FN⁰ ∩ FNₖ| / |FN⁰|; TP kept = |TP⁰ ∩ TPₖ| / |TP⁰|. Pixels pooled over all cases.
- Consensus Dice: Dice of (consensus ≥ 0.5) against the ground truth.
- grad cos = cos(∇_Z L_candidate, ∇_Z L_GT) at Z⁰, with L_GT = BCE + Dice on the true mask. Positive = the loss pushes Z toward the correct mask.

Decision rules (fixed before the results):
1. A view family is informative if its shared FP or shared FN is below the photometric family's and its TP kept is ≥ 95%.
2. A consensus target is useful if its Dice beats frozen MedSAM (paired 95% CI above 0).

## Experiment 1: do the views repeat the frozen model's errors?

| Family | Shared FP | Shared FN | TP kept | Rule 1 |
|---|---|---|---|---|
| photometric (current) | 93.8% | 98.5% | 99.5% | reference |
| A_prompt | 67.4% | 88.4% | 93.9% | fails (TP kept < 95%) |
| B_geometric | 67.3% | 92.8% | 96.9% | passes |

By prompt (shared FN): sp0.2 — photometric 99.1%, A 95.2%, B 95.9%; lp0.2 — photometric 94.4%, A 80.4%, B 72.4%.

A, by box: shrunk boxes drop the extra pixels (box0 shared FP 7.0%) but lose foreground (TP kept 74.9%). Enlarged boxes recover missed pixels (box4 shared FN 54.5%) but keep the extra pixels (shared FP 96.1%). Shifted boxes: shared FP 72–79%, shared FN 94%.

## Experiment 2: are the consensus masks better than frozen MedSAM?

| Target | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over frozen | 95% CI |
|---|---|---|---|---|---|---|---|---|
| frozen | 97.03 | 96.88 | 91.75 | 69.20 | 37.94 | 78.56 | — | — |
| A consensus | 96.56 | 96.94 | 92.69 | 70.07 | 37.90 | 78.83 | +0.27 | [+0.17, +0.37] |
| B consensus | 97.07 | 97.12 | 92.40 | 70.33 | 37.30 | 78.84 | +0.28 | [+0.04, +0.53] |
| D consensus | 96.78 | 97.09 | 92.73 | 70.40 | 37.56 | 78.91 | +0.35 | [+0.20, +0.51] |

D pseudo-label: covers 97.6% of the pixels; 99.1% of them are correct (sp0.2: 96.8%). Its foreground labels are 99.7% correct, so its errors are background labels on missed polyp pixels.

## Gradient check: does each loss push Z toward the correct mask?

| Loss | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | All | Cases with cos > 0 |
|---|---|---|---|---|---|---|---|
| CEB (current) | 0.028 | −0.009 | −0.020 | 0.066 | −0.002 | 0.013 | 66.2% |
| A | −0.432 | −0.304 | −0.440 | 0.247 | 0.405 | −0.105 | 41.0% |
| B | −0.223 | 0.045 | −0.012 | 0.188 | 0.283 | 0.056 | 52.4% |
| C | −0.376 | −0.294 | −0.377 | −0.031 | 0.136 | −0.189 | 31.6% |
| D | −0.117 | 0.405 | 0.537 | 0.010 | −0.574 | 0.052 | 53.6% |

## Verdict

1. A and B repeat fewer errors than the photometric view: shared FP falls from 93.8% to about 67%. Only B passes rule 1. A loses too much correct foreground.
2. All consensus targets pass rule 2, but the gains are small: +0.27 to +0.35 points. A target can lift the mask to about its own Dice, so A, B and D alone cannot reach E1 (+3.21 over E0 on the test set).
3. No candidate helps the largest error, the missed pixels of shrunk boxes: shared FN stays at 95–96% on sp0.2, and no consensus beats frozen on sp0.2.
4. The gradients depend on the prompt. A and C push toward the correct mask on shrunk boxes and away from it on perfect and loose boxes; D does the opposite. C points away from the correct mask in 68.4% of cases.
