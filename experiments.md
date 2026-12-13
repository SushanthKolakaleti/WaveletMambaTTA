# Experiments

**Updated:** 2026-12-13 19:31 IST

The experimental plan of the deck (Part 11) is implemented one component at a time. Each stage
answers one question. A stage starts only after the previous stage has a result.

Arm IDs follow the deck (E0–E18). They are not the IDs of `../LatentCompression/experiments.md`.
E1 is the journal name for CBES, the method arm of LatentCompression E12 (the conference method).

---

## 1. Common protocol

| Item | Value |
|---|---|
| Backbone | MedSAM ViT-B (frozen). SAM-Med2D and MedSAM2 come after Stage III. |
| Datasets | BKAI first (200 test images). Then Fundus (271 test images, OD and OC) and SCGM (407 slices). Clean images only. |
| Prompts | pp, lp0.1, lp0.2, sp0.1, sp0.2 (conference protocol). SCGM: pp only, as in the conference paper. |
| Seeds | 3 augmented views (seeds 0, 1, 2). The vMF noise and the views are the same as in CEB-MedSAM, so all arms pair image by image. |
| Optimizer | Adam, lr 2 × 10⁻³, adaptive stop (IoU ≥ 0.99 between consecutive masks, 3 times in a row), at most 100 steps |
| Tuning data | BKAI training split, first 100 images, seed 0. Never the test images. |
| Reported per run | Dice, IoU, ASD, HD95, ECE, Brier, stop step, seconds, peak GPU memory, trainable parameters |
| Comparison | Paired by (image, structure, prompt). Gain = arm Dice − baseline Dice, in Dice points. 95% paired bootstrap CI and Wilcoxon p. |
| Cost | E1 takes 0.4 s per run, so one arm on BKAI takes about 20–40 min, Fundus about 45–60 min and SCGM about 15 min. |

---

## 2. Decisions needed before the runs

| # | Question | Options | Recommendation | Status |
|---|---|---|---|---|
| D1 | What is the variable in E2–E4 ("Direct latent")? | (a) Z, as in E1; only the loss changes. (b) The Haar coefficients U. | **(a).** The deck says "one component at a time". With (a), E1 → E2/E3/E4 changes only the loss. E4 appears in Stage I and in Stage II, so it is one run; "direct wavelet refinement" then means direct latent refinement with the wavelet objective. The change of variable is tested on its own by the control E1w. | **Decided (a), 2026-12-13.** E2, E3 and E4 use `variable: spatial`. |
| D2 | In E10–E13 ("LL-only refinement"), what is restricted? | (a) Only the correction R^s of that subband; the losses use all four subbands. (b) The correction and the losses. | **(a).** The question is which frequency band needs a correction. The objective stays the same as E14, so only one thing changes. | (a) |
| D3 | Which refiner do Stage III arms use? | The Stage II winner | Use E9 unless Stage II shows that another refiner is better or equal at lower cost | E9 |
| D4 | Learning rate of the Stage II arms | The deck's 2 × 10⁻³ for all arms, or a small sweep per arm | **Sweep per arm** on the tuning data (Section 5). An lr that suits 1,048,576 free values need not suit 76 K module weights. The same sweep for every arm keeps the comparison fair. | 2 × 10⁻³ |
| D5 | λ_R of L_RSEG | Not given in the deck | Sweep {0.1, 0.3, 1, 3} on the tuning data before E17 | not set (E17 and E18 refuse to run) |

---

## 3. Arm registry

The objectives use these terms:
- L_KL = κ_b A_C(κ_e) · mean_i (1 − μ_{e,i}^⊤ μ_{b,i}): spatial compression over the 64 × 64 positions.
- L_DCR: InfoNCE over the 64 × 64 positions, z_i ~ vMF(μ_{e,i}, κ_e), temperature 1/κ_b.
- L_WKL = Σ_s w_s L_KL^s and L_WDCR = Σ_s w_s L_DCR^s: the same terms inside each subband s ∈ {LL, LH, HL, HH} (32 × 32 positions each), with w_s = ¼.
- L_RKL^s, L_RDCR^s: the subband terms with fixed reliability weights r_i^s = 2ab/(a² + b² + ε).
- L_EM: foreground entropy, λ = 10⁻⁴. L_RSEG: the cross-view reliable foreground and background loss.

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E0 | — | No adaptation | — | — | nothing | 0 | nothing |
| E1 | E0 | CEB-MedSAM | β L_KL + L_DCR + λ L_EM | μ_b = Z′/‖Z′‖, 4096 positions | Z (1,048,576 values) | adaptive, ≤ 100 | nothing |
| E1w | E1 | Variable U instead of Z | as E1 | as E1 | U (1,048,576 values) | adaptive, ≤ 100 | nothing |
| E2 | E1 | Compression moves into the subbands | β L_WKL + L_DCR + λ L_EM | KL: μ_b^s = V^s/‖V^s‖; DCR: μ_b | Z | adaptive, ≤ 100 | nothing |
| E3 | E1 | Contrastive term moves into the subbands | β L_KL + L_WDCR + λ L_EM | KL: μ_b; DCR: μ_b^s | Z | adaptive, ≤ 100 | nothing |
| E4 | E1 | Both terms move into the subbands | β L_WKL + L_WDCR + λ L_EM | μ_b^s, 4 × 1024 positions | Z | adaptive, ≤ 100 | nothing |
| E5 | E4 | Linear residual adapter | as E4 | as E4 | φ (67,648) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E6 | E4 | CNN residual adapter | as E4 | as E4 | φ (75,840) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E7 | E4 | Low-rank residual adapter | as E4 | as E4 | φ (75,776) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E8 | E4 | Mamba, 1 scan direction | as E4 | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E9 | E4 | Mamba, 4 scan directions | as E4 | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E10–E13 | E14 | Only one subband gets a correction | as E4 | as E4 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |
| E14 | E9 | None: same configuration as E9 | as E4 | as E4 | φ | — | reuses the E9 results |
| E15 | E9 | Reliability weights on compression | Σ_s w_s[β L_RKL^s + L_DCR^s] + λ L_EM | as E4 | φ | adaptive, ≤ 100 | nothing (φ reset per image) |
| E16 | E9 | Reliability weights on contrastive term | Σ_s w_s[β L_KL^s + L_RDCR^s] + λ L_EM | as E4 | φ | adaptive, ≤ 100 | nothing (φ reset per image) |
| E17 | E9 | L_RSEG replaces L_EM | β L_WKL + L_WDCR + λ_R L_RSEG | as E4; segmentation: 𝒞_F, 𝒞_B from P⁰ and P′ | φ | adaptive, ≤ 100 | nothing (φ reset per image) |
| E18 | E9 | Complete framework | Σ_s w_s[β L_RKL^s + L_RDCR^s] + λ_R L_RSEG | as E17 | φ | adaptive, ≤ 100 | nothing (φ reset per image) |

Legend:
- **E0**: frozen MedSAM.
- **E1**: CEB-MedSAM. The embedding Z is optimized directly.
- **E1w**: control. It has the E1 objective, but the variables are the Haar coefficients U = 𝒲(Z). Suffix **w** = wavelet variable. Haar is orthonormal, so with plain gradient descent E1w equals E1. With Adam the two can differ, and E1w measures that difference.
- **E2, E3, E4**: E1 with one CEB term (E2: compression; E3: contrastive) or both (E4) computed inside the subbands.
- **E5–E9**: the E4 objective, but a zero-initialized module g_φ produces the subband corrections, Ũ = U + g_φ(U). Only φ is optimized.
- **E10–E13**: E14 with the correction applied to one subband only (LL, LH, HL, HH).
- **E14**: all subbands corrected (= E9).
- **E15–E17**: E9 plus one reliability component. **E18**: all three components.
- **Target**: the fixed backward vMF directions that the CEB terms pull toward. **Steps**: adaptive stop or 100.

---

## 4. Stage 0: reproduction gate

**Question.** Does this repository give the conference numbers?

| Run | Data | Gate |
|---|---|---|
| E0 | BKAI, Fundus, SCGM | Its Dice is the frozen baseline of every later table. |
| E1 | BKAI, Fundus, SCGM | Mean Dice per prompt within 0.05 points of the stored CBES results (LatentCompression E12), and the same stop steps. Stored BKAI Dice: pp 96.88, lp0.1 96.17, lp0.2 88.93, sp0.1 80.15, sp0.2 47.50. |

The first 3 BKAI images already match exactly (journal, 14:35). If E1 does not reproduce, stop and find the cause before Stage I.

---

## 5. Stage I: establish the wavelet objective

**Question.** Does wavelet-domain CEB improve the conference method?

| Comparison | What it isolates |
|---|---|
| E1w vs E1 | The change of variable alone (Z → U), same objective |
| E2 vs E1 | Compression in the subbands |
| E3 vs E1 | Contrastive refinement in the subbands |
| E4 vs E1 | Both terms in the subbands |
| E4 vs E2, E3 | Whether the two subband terms add up |

**Order.**
1. Run E1w, E2, E3 and E4 on BKAI.
2. Report the BKAI results.
3. Run the same arms on Fundus and SCGM.

**Pass rule.** E4, or the best of E2–E4, passes if:
- its Dice gain over E1, averaged over the five prompts, is above 0, with a 95% CI above 0, on BKAI and on at least one other dataset; and
- no single prompt is more than 0.5 points below E1.

**If Stage I fails.** Stage II still runs, but with the E1 objective (spatial terms). The question "does a structured module help?" does not depend on the wavelet objective. Those arms get new names when they are defined.

**Numbers to log** (no figures): stop step per prompt, and the change of the embedding direction, mean_i (1 − cos(Ẑ_i, Z_i⁰)), per subband.

---

## 6. Stage II: establish the importance of Mamba

**Question.** Does structured, Mamba-based refinement add anything over direct wavelet refinement and simpler adapters?

**Fairness.**
- The loss is the same in every arm (the Stage I winner).
- The parameter counts are close: 67.6 K / 75.8 K / 75.8 K / 76.4 K / 76.4 K, against 1,048,576 for E4.
- The step budget is the same: adaptive stop, at most 100 steps. The time per step is reported (journal, 14:35).

**Tuning, before the test runs (D4).**
1. Sweep lr ∈ {5 × 10⁻⁴, 10⁻³, 2 × 10⁻³, 5 × 10⁻³} for each arm E4–E9 on the tuning data, prompts pp, lp0.2 and sp0.2.
2. Take the lr with the highest mean Dice for each arm.
3. Run the test sets with that lr.

**Stopping check.** E1 stops after about 3 steps with pp and lp0.1 boxes (stored mean: 3.2 and 3.4). A module that starts at zero can change the mask slowly at first, so the stopping rule can end it before it has done anything. For this reason, also run E4, E8 and E9 on the tuning data with a fixed number of steps (no early stop; T = 10, 25, 50, 100). This separates the quality of the refinement from its interaction with the stopping rule.

| Comparison | What it isolates |
|---|---|
| E5, E6, E7, E8, E9 vs E4 | A generated correction vs direct optimization of every value |
| E9 vs E5 | Spatial and cross-subband context vs a position-wise map |
| E9 vs E6 | Long-range context (selective scan) vs local context (3 × 3 conv) |
| E9 vs E7 | Input-dependent correction vs a fixed low-rank correction |
| E9 vs E8 | 4 scan directions vs 1 |

**Pass rule.** The Mamba claim holds if both of these are true:
- E9 is better than E4, with a CI above 0.
- E9 is not worse than the best of E5–E7.

If a simpler adapter ties E9, report that, and use the cheaper refiner in Stage III (D3).

---

## 7. Stage III: frequency and reliability analysis

**Question.** Which frequency bands need the correction, and do the reliability components help, mainly with loose boxes?

| Comparison | What it isolates | Main prompts |
|---|---|---|
| E10, E11, E12, E13 vs E14 | Which subband carries the useful correction | all |
| E15 vs E9 | Reliability weights on compression | all |
| E16 vs E9 | Reliability weights on contrastive refinement | all |
| E17 vs E9, and E17 vs E0 | Reliable segmentation loss instead of entropy | lp0.1, lp0.2 |
| E18 vs E9, E1 and E0 | The complete framework | all |

**Order.**
1. Run E10–E13.
2. Tune λ_R (D5).
3. Run E17.
4. Run E15 and E16.
5. Run E18.

**Loose-box target.** The conference method was 0.9–2.3 points below E0 with loose boxes. E17 and E18 meet the target if their lp0.1 and lp0.2 Dice is not below E0, without a loss on pp and sp.

**Side effect to check.** Fixing reliable background can block the recovery of missed foreground. For this, compare the missed-foreground fraction (FN / |G|) of E17 and E9 with shrunk boxes.

---

## 8. After Stage III (not in the deck's table)

| Item | Arms | What it answers |
|---|---|---|
| Magnitude preservation ablation (deck slide 54) | Final arm with `magnitude_preservation: false` (name it when it runs) | Does keeping ‖Z_i⁰‖ interact with the frequency corrections? |
| Prompt robustness (deck slide 84) | E0, E1, final arm; lp, sp and dp at 0.1, 0.2 and 0.3; every dataset, SCGM included | Dice degradation per perturbation type and level |
| Backbones (deck slide 83) | E0, E1, final arm on SAM-Med2D and MedSAM2 (implement them first) | Does the result hold on all nine backbone × dataset pairs? |
| Efficiency (deck slide 85) | E1, E4–E9, final arm | Parameters, ms per step, GPU memory, mean iterations |

---

## 9. Run order and branches

| # | Branch | Arms | Data | Starts after |
|---|---|---|---|---|
| 1 | `exp/E0-frozen` | E0 | BKAI, Fundus, SCGM | — |
| 2 | `exp/E1-ceb-medsam` | E1 | BKAI, Fundus, SCGM | 1 |
| 3 | `exp/E1w-wavelet-variable` | E1w | BKAI → others | gate of Stage 0 |
| 4 | `exp/E2-wkl-sdcr`, `exp/E3-skl-wdcr`, `exp/E4-wkl-wdcr` | E2, E3, E4 | BKAI → others | gate of Stage 0 |
| 5 | `exp/stageII-tuning` | lr sweep and fixed-step check, E4–E9 | BKAI train | Stage I result |
| 6 | `exp/E5-linear` … `exp/E9-mamba-multi` | E5–E9 | BKAI → others | 5 |
| 7 | `exp/E10-LL-only` … `exp/E13-HH-only` | E10–E13 | BKAI → others | Stage II result |
| 8 | `exp/stageIII-lambda-r` | λ_R sweep | BKAI train | Stage II result |
| 9 | `exp/E17-rseg`, `exp/E15-reliable-kl`, `exp/E16-reliable-dcr` | E17, E15, E16 | BKAI → others | 8 |
| 10 | `exp/E18-full` | E18 | BKAI → others | 9 |

Two changes to the code are needed before steps 5 and 8:
- `run.py` needs a `--split` option (BKAI train).
- The direction-change number of Section 5 must be logged.

---

## 10. What each result entry contains

1. The arm table rows of the arms in the entry, with the legend.
2. The objective of each arm and the metric definitions (Dice = 2|M ∩ G| / (|M| + |G|), and so on).
3. Per dataset and prompt: the arm Dice, the matching baseline Dice, the gain in Dice points, the 95% CI and p.
4. Stop steps, time and parameters when they differ between the arms.
5. The answer to the stage question, and what runs next.

---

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

Legend: E1 = CEB-MedSAM; E4 = direct refinement with the wavelet objective (variable U in this check; from 19:31 E4 optimizes Z, so its cost equals E1 plus the subband terms); E5–E9 = module refiners (linear, CNN, low-rank, 1-scan Mamba, 4-scan Mamba); E18 = complete framework. E18 ran with λ_R = 1 as a placeholder, only to measure cost. The GPU is shared with another process, so the times are indicative.
