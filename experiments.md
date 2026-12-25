# Experiments

**Updated:** 2026-12-25 15:08 IST (T6C entry, end of the gate stage)

The experimental plan of the deck (Part 11) is implemented one component at a time. Each stage
answers one question. A stage starts only after the previous stage has a result.

Arm IDs follow the deck (E0–E18). They are not the IDs of `../LatentCompression/experiments.md`.
E1 is the journal name for CBES, the method arm of LatentCompression E12 (the conference method).

---

## 0. Flow of experiments

*Added 2026-12-22 15:34 IST.* All results are BKAI test (200 images, 5 prompts, 3 seeds), mean Dice over the
5 prompts. Fundus and SCGM have not run yet. Each step lists its result and the motive for the next step.

| # | Step | Where | Question | Result | Motive for the next step |
|---|---|---|---|---|---|
| 1 | Stage 0 | branches E0, E1 | Does this repository reproduce the conference method? | Yes. E0 78.72, E1 81.93 (+3.21 over E0), equal to the stored CBES rows. | E1 is the baseline of Stage I. |
| 2 | Stage I | branches E1w, E2, E3, E4 | Does wavelet-domain CEB beat E1? | No. E1w 82.00, E2 81.90, E3 82.00, E4 81.95; every gain over E1 is below 0.1 point. E4t (E4 at lr 5 × 10⁻³) 82.79, but −3.77 on lp0.2, so it fails the per-prompt rule. | The objective alone gives no gain. Test whether a structured refiner does (Stage II). |
| 3 | Stage II | branches E5–E9 | Does a Mamba-generated correction beat direct refinement (E4)? | No. E5 79.29, E6 78.90, E7 80.83, E8 78.72, E9 78.74. Every refiner is below E4; E9 equals E0. | Run Stage III as planned, and find out why E9 does nothing. |
| 4 | Stage III | branches E10–E18 | Which subband needs the correction? Do the reliability parts help? | E10–E16 78.71–78.74 (they build on E9, so they inherit its failure). E17 and E18 80.09. | The question of Stage III cannot be answered while E9 equals E0. |
| 5 | Mamba diagnostic | branch E9, `results/E9/mamba_diagnostic/` | Why does E9 not change the mask? | The Mamba output is too weak at the start (feature norm 0.013, linear 0.63). The adaptive stop ends the run after about 3 steps. A LayerNorm on the mixer output raises the stop step from 3.2 to 18.5. | With the refiner fixed, does Mamba then help? This is a check of the claim, not a variation of the method. |
| 6 | Novelty checks H1–H3 | separate worktrees, branches `H1(…)`, `H2(…)`, `H3(…)`, folder `novelty/` | Is the claim "Mamba uses spatial context to correct the latent" true? Three hypotheses, one per branch. | H1 (supervised refiners trained across images, with LayerNorm): mamba 95.40, linear 95.48, mamba_local 95.47. Not supported. H2 (same refiner, only the guidance changes): second-view guidance 76.85; guidance from the GT-corrected latent 82.66 (+5.81, CI [4.55, 7.15]). The second view repeats 98.9% of the missed pixels and 94.9% of the extra pixels of frozen MedSAM. H3 (equal conditions, lr 5 × 10⁻³): mamba 79.94, linear 80.13 (−0.19, CI [−0.27, −0.10]). Not supported. | The bottleneck is the guidance signal (the loss), not the architecture. Test losses that give a corrective signal. |
| 7 | Loss pre-checks | worktree `WaveletMambaTTA_losses/L`, branch `L(Corrective-loss-candidates)`, folder `losscheck/` | Do candidate losses A–D give a signal that does not repeat the frozen errors? | 100 train images × 5 prompts. Only B passes both pre-check rules. A, B and D consensus targets beat frozen by +0.27 to +0.35 only, and none improves sp0.2. CEB points toward the GT gradient in 66% of cases; A 41%, B 52%, C 32%, D 54%. Details: `losscheck/PRECHECK_REPORT.md`. | B is the only candidate worth a test. Run Option 2. |
| 8 | Option 2: L1 and L1B (finished 2026-12-22 16:59) | same worktree, `run_option2.sh` | Does B add to CEB? | No. L1 81.92 (= E1), L1B 80.88: −1.05 (CI [−1.29, −0.81]). B gains on loose boxes (lp0.1 +0.19) and loses on shrunk boxes (sp0.1 −2.10, sp0.2 −3.66). | B pulls toward a consensus that misses the same polyp region, so it blocks the recovery CEB gives on shrunk boxes. Before another loss, test whether the refiner and the latent can carry the needed correction at all (T1–T5). |
| 9 | T1: architecture compatibility | branch `T1(Mamba-architecture-compatibility)`, folder `diagnostics/` | Can the refiner carry a correction at all, given a correct (GT) signal? | Yes for mamba with LayerNorm: the signal reaches every part by step 2, sp0.2 rises from 37.57 to 91.50 in 10 GT steps, and the correction stays inside the region (error 0.018, 0.7% leak; linear leaks 10%). Limit: every correction lies in a ≤ 33-dimensional subspace per position. | Measure the correction MedSAM needs (T2, oracle on Z), including its rank. |
| 10 | T2: oracle latent optimization | branch `T2(Oracle-latent-optimization)`, folder `diagnostics/` | Can the frozen decoder give the correct mask from some embedding, for every box? | Yes: Z optimized with the GT loss reaches 98.08 on every prompt (frozen 78.59), and recovers the polyp outside a shrunk box (missed pixels outside the box 51.17% → 2.01% on sp0.2). Shrunk boxes need a large change (d_rel 0.50 vs 0.13 for pp). The Adam oracle correction is spread over the grid and has rank90 72–122 (> 33). | Test the loss terms against this oracle direction (T3). |
| 11 | T3: loss direction analysis | branch `T3(Loss-direction-analysis)`, folder `diagnostics/` | Do the label-free terms push Z toward the T2 correction? | No. KL and DCR (spatial and wavelet) are blind to the mask (cos with the GT gradient 0.000; a 2% step changes P by < 0.003); DCR points away from the oracle in 94% of cases and dominates E1. em and rseg move the mask but raise P on missed and extra pixels alike (em +0.151 / +0.140). The terms do not conflict. | The objective is the broken link. Check that the refiner learns a supervised correction (T4), then design a term that separates missed foreground from background (T5). |
| 12 | T4: supervised refiner test | branch `T4(Supervised-refiner-test)`, folder `diagnostics/` | With a correct per-image signal, does the refiner reach what direct optimization reaches? | Yes: with the GT mask loss every refiner reaches 98.07 (direct 98.08) on every prompt, and faster (step 10: mamba +2.93 over direct). No refiner copies the exact T2 latent (e_lat 0.61–0.78), but each finds another correction with the same mask. Mamba has no advantage over linear. | Refiner and latent are capable; the objective is the bottleneck. Design a label-free term for missed foreground (T5). |
| 13 | T5: label-free target for missed foreground (pre-check) | branch `T5(Missed-foreground-objective)`, folder `diagnostics/` | Is there a label-free target that adds missed polyp without adding extra pixels? | No target passed. The embedding-prototype target recovers 83% of missed pixels on sp0.2 with 91% precision (37.94 → 89.10), but adds wrong labels on perfect and loose boxes (pp −8.45). A gate (edge occupancy) chosen on images 0–99 fails on held-out images 100–199 (pp −0.91; sp0.2 +6.72). No objective was run. | Find a label-free gate that detects a box cutting the polyp (pre-check on new held-out images). |
| 14 | T6A: expanded-box response gate | branch `T6A(Expanded-box-response-gate)`, folder `diagnostics/` | Does the frozen mask's response to a 20% larger box tell when the T5 prototype target should be applied? | No (rule fails). The prototype target helps almost only on shrunk boxes (useful in 93–98% of sp cases, 0–2% of pp/lp). s_A (share of candidates confirmed by the larger box): AUC 0.71, lp0.2 −5.37. growth (|E|/|M⁰|): AUC 0.80, pp unchanged, but lp0.2 −10.60, because loose boxes also grow. The polyp share of the added pixels separates the cases (96–99.9% sp vs 0.6–9.6%), but needs GT. | Test where the prototype candidates lie relative to the box (T6B). |
| 15 | T6B: prototype position gate | branch `T6B(Prototype-spatial-distribution-gate)`, folder `diagnostics/` | Does the position of the prototype candidates relative to the box tell when the T5 prototype target should be applied? | No (rule fails). R_out (share of candidates outside the box): AUC 0.46; about half of the candidates lie outside the box on every prompt. out_mass (outside candidates / frozen mask size): AUC 0.84, sp0.2 +48.36, but misses sp0.1 (−0.08) and loses −0.55 to −1.51 on pp/lp. Outside candidates are background on pp/lp (precision 0.0–0.2%) and polyp on sp0.2 (82%). | Test MedSAM's predicted IoU (T6C). |
| 16 | T6C: predicted-IoU gate | branch `T6C(Predicted-IoU-gate)`, folder `diagnostics/` | Does MedSAM's own predicted IoU tell when the T5 prototype target should be applied? | No (rule fails, AUC 0.60). The predicted IoU stays at 0.48–0.54 on every prompt, while the actual IoU ranges from 0.23 (sp0.2) to 0.94 (pp); Spearman 0.36. The best τ turns the gate on for 89–98% of cases (pp −7.18, lp0.2 −13.02). No gate of T6A–T6C passed, so none goes to confirmation on images 300–399. | Decision by the author: the gate stage gave no label-free gate. |
| 17 | Next (planned) | — | How can refinement recover missed polyp pixels with shrunk boxes without adding extra pixels? | — | The pre-checks show that the dominant error with shrunk boxes is missed pixels that every view repeats (95–96% on sp0.2). |

Legend:
- **E0**: frozen MedSAM. **E1**: CEB-MedSAM, the embedding Z optimized directly (conference method). **E1w–E18**: see Section 3.
- **E4t**: E4 with lr 5 × 10⁻³ (suffix **t** = tuned lr), from the Stage II lr sweep.
- **mamba / linear / cnn**: the refiner g_φ of E9, E5 and E6, with a LayerNorm on the mixer output.
- **mamba_local**: mamba with each position read as its own length-1 sequence. It has the same weights but no spatial context.
- **mamba_shuffled**: mamba that scans the positions in a random order.
- **Guidance (H2)**: the target the loss pulls toward. **second_view** = the augmented view Z′ (as E9). **corrected** = a latent Z* optimized toward the GT mask.
- **A–D**: A = prompt-consistency loss (perturbed boxes), B = geometric-view consistency loss (flips and zoom), C = CRF-like image-evidence pairwise loss, D = confident pseudo-label loss.
- **L1** = CEB only (equals E1). **L1B** = CEB + w · B, with w chosen on the training data.
- **Missed pixels** = false negatives (FN); **extra pixels** = false positives (FP).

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

### Arms added after the plan

*Added 2026-12-22 16:08 IST.* These arms are not in the deck. The names are the ones used in each branch's
report. Inside one check, a name keeps its meaning; across checks, the prefix says which check it belongs to
(for example, "H1 linear" and "H3 linear" are different arms). GT = ground-truth mask.

**Stage II tuning (branch E4).**

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| E4t | E4 | lr 5 × 10⁻³ instead of 2 × 10⁻³ (best of the Stage II lr sweep) | as E4 | as E4 | Z | adaptive, ≤ 100 | nothing |

Chosen lr of the Stage II arms (same sweep): E5 5 × 10⁻³, E6 2 × 10⁻³, E7 5 × 10⁻³, E8 5 × 10⁻⁴, E9 2 × 10⁻³.
The Stage II baseline in the branches is E4t (`summary_vs_E4t.csv`).

**Mamba diagnostic (branch E9, `results/E9/mamba_diagnostic/`).** 20 BKAI training images, sp0.2, seed 0, 100 fixed steps.

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | lr | Steps | What carries forward |
|---|---|---|---|---|---|---|---|---|
| `Z` | E0 | as E4t | as E4 (label-free) or BCE + Dice on GT | second-view subbands, or GT | Z | 5 × 10⁻³ | 100 fixed | nothing |
| `lowrank` | E0 | as E7 | same | same | A, B | 5 × 10⁻³ | 100 fixed | nothing |
| `linear` | E0 | as E5 | same | same | φ | 5 × 10⁻³ | 100 fixed | nothing |
| `mamba` | E0 | as E9 | same | same | φ | 2 × 10⁻³ | 100 fixed | nothing |
| `mamba_ln` | `mamba` | LayerNorm (no parameters) on the Mamba output h before W_out | same | same | φ | 2 × 10⁻³ | 100 fixed | nothing |

**H1: spatial dependency check (branch `H1(Spatial-dependency-hypothesis)`).** The refiners are trained once with GT
on BKAI training images 0–699 and then applied to the test images. They are not label-free.

| Arm ID | Baseline | What changed | Loss | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| H1 frozen | — | no refiner (= E0) | — | — | nothing | 0 | nothing |
| H1 linear | H1 frozen | position-wise linear mixer, hidden 36, LayerNorm (76,120 weights) | BCE + Dice on GT | GT mask | refiner weights | 10 epochs, lr from {3e-4, 1e-3, 3e-3} | trained weights, to all test images |
| H1 cnn | H1 frozen | 3 × 3 convolution mixer (75,840) | same | same | same | same | same |
| H1 mamba_local | H1 frozen | Mamba; each position is its own sequence of length 1 (76,448) | same | same | same | same | same |
| H1 mamba | H1 frozen | Mamba, four scan directions, LayerNorm (76,448) | same | same | same | same | same |
| H1 mamba_shuffled | H1 frozen | H1 mamba with the positions permuted before the scans, new order per image | same | same | same | same | same |

**H2: guidance check (branch `H2(Loss-guidance-hypothesis)`).** 50 BKAI training images × pp, lp0.2, sp0.2, seed 0.
Each guidance runs with two variables: `mamba` (four-direction Mamba with LayerNorm, lr 2 × 10⁻³) and `direct`
(Z itself, lr 5 × 10⁻³, as E4t).

| Arm ID | Baseline | What changed | Loss | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| second_view | frozen | the project objective (as E9) | L_WKL + L_WDCR + λ L_EM | subbands of the augmented view Z′ | the variable | 100 fixed | nothing |
| own | second_view | control: no new information | same | subbands of the image's own Z⁰ | same | same | nothing |
| corrected | second_view | correct target, same loss form | same | subbands of Z*, an embedding already optimized toward the GT (`direct` + ground_truth) | same | same | nothing |
| ground_truth | second_view | supervised upper reference | BCE + Dice on GT | GT mask | same | same | nothing |

**H3: equal-condition check (branch `H3(Architectural-advantage-hypothesis)`).** Label-free, BKAI test, 3 seeds.
Each arm's lr from {5e-4, 1e-3, 2e-3, 5e-3, 1e-2} on 50 training images; all chose 5 × 10⁻³.

| Arm ID | Baseline | What changed | Objective | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| H3 mamba | E9 | E9 + LayerNorm on the Mamba output | as E9 | as E9 | φ (76,448) | adaptive, ≤ 100 | nothing (φ reset per image) |
| H3 mamba_local | H3 mamba | each position is its own sequence of length 1: same weights, no exchange | same | same | φ (76,448) | same | same |
| H3 mamba_shuffled | H3 mamba | positions permuted before the scans and restored after; one order per image | same | same | φ (76,448) | same | same |
| H3 linear | H3 mamba | position-wise linear mixer, hidden 36 | same | same | φ (76,120) | same | same |

**Loss study (worktree `WaveletMambaTTA_losses/L`, branch `L(Corrective-loss-candidates)`).** Label-free. The variable
is Z (as E1), lr 2 × 10⁻³, adaptive stop. CEB = the E1 objective, β L_KL + L_DCR + λ L_EM. The candidate weight w is
chosen on 50 training images (pp, lp0.2, sp0.2) from {0.1, 1, 10, 100} (C: {0.01, 0.1, 1, 10, 100}).

| Arm ID | Baseline | What changed | Loss | Target by stage | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|---|
| L1 | E0 | none: CEB only (= E1; checked equal on 10 cases) | CEB | as E1 | Z | adaptive, ≤ 100 | nothing |
| LA, LB, LC, LD | E0 | candidate loss alone | L_A, L_B, L_C or L_D | see the legend | Z | adaptive, ≤ 100 | nothing |
| L1A, L1B, L1C, L1D | L1 | CEB + w · candidate | CEB + w L_X | as E1, plus the candidate's target | Z | adaptive, ≤ 100 | nothing |

Legend:
- **Suffix letter A–D** = the candidate loss. **L1** prefix = CEB is kept; **L** alone = the candidate replaces CEB.
- **A, prompt consistency**: the target is the mean of the masks from 9 boxes (the given box, 2 shrunk, 2 enlarged, 4 shifted by 5%). Loss: soft BCE toward it.
- **B, geometric consistency**: the target is the mean of 5 masks (original, horizontal flip, vertical flip, both flips, 1.25× zoom-out), each mapped back. Loss: soft BCE toward it.
- **C, image evidence**: a pairwise loss, the mean over pixel pairs of w_ij (P_i − P_j)², with w_ij = exp(−‖I_i − I_j‖²/2σ_c² − ‖r_i − r_j‖²/2σ_s²) (I = colour, r = position; σ_c = 0.1, σ_s = 2). The pairs are offsets of 1, 2 and 4 cells in 4 directions on the 256 grid. It needs no second mask.
- **D, confident pseudo-labels**: the mean of all 13 masks, kept only where ≥ 0.9 (foreground) or ≤ 0.1 (background). Loss: BCE on the kept pixels.
- Only L1 and L1B run on the test set (Option 2). The other arms stopped after the pre-checks.

### What each experiment does

Every adapted arm runs the same loop on each test image:
1. Encode the image x and its augmented view x′ once: Z⁰ = E(x), Z′ = E(x′).
2. Change a variable so that the loss decreases. The loss pulls the refined embedding toward Z′ (CEB terms) and makes the mask confident (segmentation term).
3. Decode the refined embedding with the frozen mask decoder after each step.
4. Stop when the mask stops changing.

The arms differ only in two things: what the variable is, and where the CEB terms are computed.

**E0 — Frozen MedSAM.** The box goes into MedSAM and the mask comes out. Nothing is optimized. Every gain is measured against this mask.

**E1 — CEB-MedSAM (conference method).** The variable is the embedding Z itself: 256 × 64 × 64 = 1,048,576 free values, initialized at Z⁰.
- At each position i, the direction Z_i/‖Z_i‖ is the mean of a vMF distribution e_i, with κ_e = 1024.
- The compression term L_KL pulls each direction toward the direction of the augmented embedding at the same position, Z′_i/‖Z′_i‖.
- The contrastive term L_DCR draws a sample z_i from e_i. It asks z_i to match Z′_i better than every other position Z′_j, which keeps the positions distinct.
- L_EM sharpens the confident foreground pixels.
- Each value moves along its own gradient. The decoded embedding keeps the original norms ‖Z_i⁰‖.
- Question: does this repository reproduce the conference numbers?

**E1w — Control: wavelet variable.** The loss is the same as E1. The variables are the four Haar subbands U = 𝒲(Z) instead of Z. The Haar transform is a rotation, so plain gradient descent would give exactly E1. Adam scales each coordinate separately, so the result can differ.
- Question: does a change of coordinates alone change the result? Any gain of E2–E4 must be larger than this effect.

**E2 — Wavelet compression.** Same as E1, except that the compression term is computed inside each subband. Z is split into LL, LH, HL and HH (each 256 × 32 × 32). In each subband, every position is pulled toward the same position of the augmented subband V^s. The four subband terms are averaged with w_s = ¼. The contrastive term stays spatial.
- Question: does compressing each frequency band separately help?

**E3 — Wavelet contrastive refinement.** Same as E1, except that the contrastive term is computed inside each subband. A sample from subband s competes only with the other positions of the same subband of V, never with other subbands. The compression term stays spatial.
- Question: does contrastive refinement per frequency band help?

**E4 — Wavelet compression and contrastive refinement.** Both CEB terms are computed inside the subbands. The variable is still Z.
- Question: does the full wavelet-domain CEB beat E1?
- E4 is also the "direct wavelet refinement" baseline of Stage II.

**E5–E9 — A module generates the correction.** The loss is the same as E4, but Z is no longer a free variable. A small module g_φ reads the four subbands of Z⁰ at every position (F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^1024) and outputs a residual for each subband: Ũ = U + g_φ(U). The refined embedding is 𝒲⁻¹(Ũ). The last layer of g_φ starts at zero, so step 0 gives exactly the frozen MedSAM mask. Only φ (about 76 K values) is optimized, and φ is reset for every image. Because one φ makes every correction, the corrections of neighbouring positions and of the four subbands move together.
- **E5 — Linear adapter.** Projects 1024 → 32, applies one linear map, and projects back. Each position is corrected from its own four subband vectors only, with no spatial context.
- **E6 — CNN adapter.** Same as E5, with a 3 × 3 convolution in place of the linear map. Each correction also sees its 8 neighbours (local context).
- **E7 — Low-rank adapter.** The correction is a fixed rank-37 matrix A Bᵀ that does not depend on the input. It tests whether fewer free values alone explain any gain.
- **E8 — Unidirectional Mamba.** A selective state-space block reads the 32 × 32 grid as one sequence, row by row. Each correction can use the context of all earlier positions, and the block decides at each position how much context to keep.
- **E9 — Multidirectional Mamba.** The same block reads the grid in four orders (rows forward and back, columns forward and back) with shared weights, and the four outputs are averaged. Every position then sees context from every side. This is the proposed refiner.
- Question: does the Mamba-generated correction beat direct optimization (E4) and the simpler adapters?

**E10–E13 — One subband only.** These are E14 with the correction applied to one subband only: LL (E10, the coarse content), LH (E11), HL (E12) or HH (E13, diagonal detail). The other three subbands stay at their frozen values. The loss still uses all four subbands.
- Question: which frequency band needs the correction?

**E14 — All subbands.** The same configuration as E9, so it reuses the E9 results. It is the reference of E10–E13.

**E15 — Reliability-weighted compression.** E9, but each position's KL term gets a weight r_i^s = 2ab/(a² + b² + ε), where a and b are the magnitudes of that subband vector in Z⁰ and in Z′. The weight is 1 when the two views agree in magnitude and near 0 when they do not. Unreliable coefficients therefore pull less. The weights are fixed before the optimization.
- Question: does down-weighting view-dependent coefficients help the compression term?

**E16 — Reliability-weighted contrastive refinement.** E9 with the same weights r_i^s on the per-position contrastive terms.
- Question: does the same weighting help the contrastive term?

**E17 — Reliable segmentation loss.** E9, with L_EM replaced by L_RSEG. The frozen decoder predicts twice: P⁰ from Z⁰ and P′ from Z′.
- Pixels that both views call foreground (both ≥ 0.95) are pushed to stay foreground.
- Pixels that both views call background (both ≤ 0.05) are pushed to stay background.
- Each pixel is weighted by the agreement 1 − |P⁰ − P′|.
- Unlike L_EM, this loss also protects background, so a loose box should no longer grow the mask.
- Question: does it close the loose-box gap (the conference method was 0.9–2.3 points below E0)?

**E18 — Complete framework.** E9 with all three reliability components: the weighted compression (E15), the weighted contrastive term (E16) and L_RSEG (E17).
- Question: does the full method beat E9, E1 and E0?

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

*Note 2026-12-22 15:34 IST:* the branches were created with the names `<Arm>(<short description>)`, for example
`E9(Multidirectional-Mamba)`. The `exp/…` names below are the original plan. The Stage II lr sweep and the
fixed-step check are on the E4 branch (`results/E4/tuning_lr.csv`, `fixed_steps.csv`). Steps 5–8 of Section 0
are not in this table: they use separate worktrees.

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

*Entries from Stage 0 to Option 2 added 2026-12-22 16:08 IST, from the reports on each branch.* Unless stated,
the data are the BKAI test set (200 images), MedSAM ViT-B, clean images. Arms are defined in Section 3 and in
"Arms added after the plan". Metric: Dice = 200 |M ∩ G| / (|M| + |G|), mask M, ground truth G. Gain = arm Dice −
baseline Dice in Dice points, paired by image; 95% CI = paired bootstrap. pp = perfect box; lpS / spS = each side
moved out / in by S × box size. "Mean" = mean of the five prompts.

### 2026-12-25 15:05 IST — T6C: MedSAM's predicted IoU as the gate (end of the gate stage)

Branch `T6C(Predicted-IoU-gate)`, folder `diagnostics/`. Report: `diagnostics/T6C_REPORT.md`.

**Why this experiment.** T6A and T6B failed. The mask decoder also outputs a predicted IoU for its own mask. If that
prediction is low when the box cuts the polyp, it is a gate that costs nothing.

**The experiment.** BKAI training images 200–299, 5 prompts, seed 0 (500 cases; the T6A/T6B cases). GT scores only. The
T5 prototype method is frozen. The evaluation and the rule are the shared `gates.py` (see the T6A entry).
- pred_IoU = the decoder's `iou_predictions` output for b (`multimask_output=False`); with several boxes, the minimum.
- **s_C** = 1 − pred_IoU. Gate score; higher → apply V1. true_IoU = |M⁰ ∩ G| / |M⁰ ∪ G| checks pred_IoU.
- Rule: pass if (a) sp0.1 and sp0.2 gain CI > 0, (b) pp, lp0.1, lp0.2 gain ≥ −0.5, (c) AUC ≥ 0.75.

Legend: b = given box; M⁰ = frozen mask; G = ground truth; V1 = M⁰ ∪ proto, the T5 prototype target without a gate.

**Results.**

| Prompt | pred_IoU (mean ± SD) | true_IoU | Frozen → gated | Gain | Gate on |
|---|---|---|---|---|---|
| pp | 0.544 ± 0.045 | 0.938 | 96.78 → 89.60 | −7.18 | 89% |
| lp0.1 | 0.518 ± 0.044 | 0.935 | 96.62 → 85.22 | −11.40 | 96% |
| lp0.2 | 0.479 ± 0.058 | 0.852 | 91.83 → 78.81 | −13.02 | 98% |
| sp0.1 | 0.518 ± 0.051 | 0.555 | 70.90 → 88.09 | +17.19 | 96% |
| sp0.2 | 0.481 ± 0.052 | 0.230 | 36.90 → 87.19 | +50.29 | 96% |

Legend: gain in Dice points, paired by image; gate on = share of cases where V1 is applied. AUC 0.601; τ = 0.390 (the
5% quantile); Spearman(pred_IoU, true_IoU) = 0.36 over all cases. CIs, precision, recall, added FP: T6C_REPORT.md.

Answer: **T6C fails.** The predicted IoU does not follow the box error, so the best τ turns the gate on almost
everywhere, which equals the ungated V1. A likely cause (not tested): MedSAM fine-tuned the decoder for masks only, so
the IoU head kept SAM's weights.

**End of the gate stage.** No gate passed on images 200–299, so none goes to confirmation on images 300–399.

| Gate | AUC | (a) | (b) | (c) |
|---|---|---|---|---|
| T6A s_A | 0.711 | pass | fail | fail |
| T6A growth | 0.801 | pass | fail | pass |
| T6B R_out | 0.461 | pass | fail | fail |
| T6B out_mass | 0.843 | fail | fail | pass |
| T6C s_C | 0.601 | pass | fail | fail |

Every gate fails (b): on perfect or loose boxes it turns V1 on often enough to cost more than 0.5 points.

### 2026-12-25 14:55 IST — T6B: position of the prototype candidates as the gate

Branch `T6B(Prototype-spatial-distribution-gate)`, folder `diagnostics/`. Report: `diagnostics/T6B_REPORT.md`.

**Why this experiment.** T6A failed because a larger box also grows the mask on loose boxes. T6B asks where the
prototype candidates lie. If the box cuts the polyp, the missed polyp lies outside the box, so many candidates should
lie outside it. On a perfect or loose box, outside candidates should be background.

**The experiment.** BKAI training images 200–299, 5 prompts, seed 0 (500 cases; the T6A cases). GT scores only. The T5
prototype method is frozen. The evaluation and the rule are the shared `gates.py` (see the T6A entry).
- C = proto \ M⁰; V1 = M⁰ ∪ proto (the ungated T5 target).
- **R_out** = |C outside b| / |C| (0 if C is empty). Primary score; higher → apply V1.
- **out_mass** = |C outside b| / |M⁰|. Secondary score.
- Rule: pass if (a) sp0.1 and sp0.2 gain CI > 0, (b) pp, lp0.1, lp0.2 gain ≥ −0.5, (c) AUC ≥ 0.75.

Legend: b = given box; M⁰ = frozen mask; proto = T5 prototype test; V1 = the T5 prototype target without a gate.

**Results.** Where the candidates lie:

| Prompt | V1 gain | Useful cases | R_out | out_mass | Precision inside b | Precision outside b |
|---|---|---|---|---|---|---|
| pp | −9.29 | 2% | 0.56 | 0.24 | 21.0% | 0.2% |
| lp0.1 | −12.00 | 0% | 0.45 | 0.27 | 6.2% | 0.0% |
| lp0.2 | −13.23 | 0% | 0.49 | 0.31 | 2.9% | 0.0% |
| sp0.1 | +17.43 | 93% | 0.51 | 0.54 | 92.7% | 45.9% |
| sp0.2 | +52.09 | 98% | 0.63 | 2.21 | 98.2% | 82.2% |

Gated Dice (frozen → gated, gain; gate on):

| Gate (AUC) | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Rule |
|---|---|---|---|---|---|---|
| R_out (0.461) | 96.78 → 87.54, −9.24 (87%) | 96.62 → 84.92, −11.70 (71%) | 91.83 → 78.85, −12.98 (69%) | 70.90 → 88.32, +17.43 (100%) | 36.90 → 88.99, +52.09 (98%) | fails (b), (c) |
| out_mass (0.843) | 96.78 → 96.23, −0.55 (1%) | 96.62 → 95.55, −1.07 (2%) | 91.83 → 90.32, −1.51 (3%) | 70.90 → 70.82, −0.08 (7%) | 36.90 → 85.25, +48.36 (87%) | fails (a), (b) |

Legend: gain in Dice points, paired by image; gate on = share of cases where V1 is applied. CIs, precision, recall and
added FP: T6B_REPORT.md.

Answer: **T6B fails.** R_out does not separate the cases, because about half of the candidates lie outside the box on
every prompt. out_mass separates the cases (AUC 0.84) and gets most of the sp0.2 gain, but misses sp0.1, and the few
pp/lp cases it turns on cost more than 0.5 points. The position of a candidate alone does not identify it as polyp.

Next: T6C, MedSAM's predicted IoU.

### 2026-12-25 14:41 IST — T6A: expanded-box response as the gate

Branch `T6A(Expanded-box-response-gate)`, folder `diagnostics/`. Report: `diagnostics/T6A_REPORT.md`.

**Why this experiment.** T5 found a label-free source of missed polyp: the embedding-prototype test recovers 83% of the
missed pixels on sp0.2 with 91% precision. Applied to every case, it adds wrong pixels on perfect and loose boxes
(pp −8.45), and the T5 gate (edge occupancy) did not generalize. The next stage tests three gates independently on new
images (T6A–T6C), with the prototype method frozen; no loss and no refiner. T6A asks: if a box cuts the polyp, does a
20% larger box reveal more of it, in the same place as the prototype candidates?

**The experiment.** BKAI training images 200–299 (not used before), 5 prompts, seed 0 (500 cases). GT scores only.
- proto = T5 prototype test (unchanged); C = proto \ M⁰; V1 = M⁰ ∪ proto (the ungated T5 target).
- M_exp = frozen mask from b with each side out by 20%; E = M_exp \ M⁰.
- **s_A** = |E ∩ C| / |C| (primary score; higher → apply V1). **growth** = |E| / |M⁰| (secondary).
- gain = Dice(V1) − Dice(M⁰); useful if gain > 0, harmful if gain < 0.
- Rule (fixed in `gates.py` before the run; the same for T6A–T6C): AUC = P(score useful > score harmful); τ = score
  quantile (5–95%) with the highest mean gated Dice on these images; gated target = V1 if score > τ, else M⁰.
  Pass if (a) gated Dice beats frozen on sp0.1 and sp0.2 (CI > 0), (b) gain ≥ −0.5 on pp, lp0.1, lp0.2, (c) AUC ≥ 0.75.
  A pass selects the gate for confirmation on images 300–399.

Legend: b = given box; M⁰ = frozen mask; G = ground truth; V1 = the T5 prototype target without a gate.

**Results.** Where V1 helps:

| Prompt | V1 gain | Useful cases | Polyp share of E | s_A | growth |
|---|---|---|---|---|---|
| pp | −9.29 | 2% | 9.6% | 0.37 | 0.19 |
| lp0.1 | −12.00 | 0% | 2.1% | 0.47 | 0.64 |
| lp0.2 | −13.23 | 0% | 0.6% | 0.42 | 1.01 |
| sp0.1 | +17.43 | 93% | 96.2% | 0.74 | 0.82 |
| sp0.2 | +52.09 | 98% | 99.9% | 0.55 | 2.12 |

Gated Dice (frozen → gated, gain):

| Gate (AUC) | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Rule |
|---|---|---|---|---|---|---|
| s_A (0.711) | 96.78 → 95.85, −0.93 | 96.62 → 92.96, −3.66 | 91.83 → 86.46, −5.37 | 70.90 → 89.02, +18.13 | 36.90 → 86.45, +49.55 | fails (b), (c) |
| growth (0.801) | 96.78 → 96.78, 0.00 | 96.62 → 90.87, −5.74 | 91.83 → 81.23, −10.60 | 70.90 → 86.66, +15.77 | 36.90 → 88.99, +52.09 | fails (b) |

Legend: gain in Dice points, paired by image. Full tables with CIs, precision, recall and added FP: T6A_REPORT.md.

Answer: **T6A fails.** A gate must recognize a box that cuts the polyp, because V1 helps almost only then. s_A does not
separate the cases. growth keeps pp unchanged but also fires on loose boxes, where a larger box adds background.
The polyp share of the added pixels would separate the cases, but it needs the ground truth.

Next: T6B, the position of the prototype candidates relative to the box.

### 2026-12-25 11:38 IST — T5: label-free target for missed foreground (pre-check)

Branch `T5(Missed-foreground-objective)`, folder `diagnostics/`. Report: `diagnostics/T5_REPORT.md`.

**Why this experiment.** T1–T4 placed the bottleneck in the objective: the refiner and the latent can carry the
correction, but no label-free term finds the missed polyp (T3). A new term needs a label-free target that marks
missed foreground and leaves true background alone. The target is checked offline against GT before any objective runs.

**The experiment.** Step 1: BKAI training images 0–99, 5 prompts (500 cases). Label-free targets from frozen MedSAM:

| Target | Definition |
|---|---|
| V1 proto | M⁰ ∪ proto; proto_i = [cos(z_i, f) > cos(z_i, q)] inside b expanded by 50%; f = mean unit embedding where P⁰ ≥ 0.95, q = where P⁰ ≤ 0.05 outside b expanded by 50% |
| V2 expand | M⁰ ∪ M_exp; M_exp = frozen mask from b with each side out by 20% |
| V3 both | M⁰ ∪ (M_exp ∩ proto) |
| V4 gated | M⁰ ∪ proto if e > τ, else M⁰; e = share of the border of b covered by M⁰ |

Legend: M⁰ = frozen mask from the given box b; z_i = unit vectors of Z⁰ on the 64 × 64 grid.
Rule (fixed before the run): (a) Dice above frozen on sp0.1 and sp0.2 (CI > 0); (b) at most 0.5 below frozen on pp,
lp0.1, lp0.2. Step 2 (V4): τ chosen on images 0–99, the rule applied on images 100–199 only.

**Results.** Step 1 (images 0–99):

| Target | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Rule |
|---|---|---|---|---|---|---|---|
| frozen | 97.03 | 96.88 | 91.75 | 69.20 | 37.94 | 78.56 | — |
| V1 proto | 88.58 | 85.64 | 79.62 | 89.15 | 89.10 | 86.42 | fails (b) |
| V2 expand | 91.76 | 75.62 | 61.66 | 97.22 | 77.85 | 80.82 | fails (b) |
| V3 both | 95.72 | 93.17 | 87.15 | 94.04 | 75.16 | 89.05 | fails (b) |

V1 on sp0.2: 83.1% of the missed pixels recovered, 91.3% of its new labels are polyp. On pp and lp0.2: precision
14.9% and 3.8%.

Step 2 (V4, τ = 0.05, held-out images 100–199):

| Prompt | Frozen | V4 | Gain | 95% CI | Gate on |
|---|---|---|---|---|---|
| pp | 96.88 | 95.96 | −0.91 | [−1.58, −0.37] | 20% |
| lp0.1 | 96.63 | 96.45 | −0.17 | [−0.51, 0.00] | 3% |
| lp0.2 | 90.85 | 90.36 | −0.49 | [−1.22, −0.01] | 5% |
| sp0.1 | 70.45 | 75.72 | +5.27 | [+3.70, +7.04] | 38% |
| sp0.2 | 37.89 | 44.61 | +6.72 | [+3.66, +10.08] | 18% |

Answer: **no target passed, so no T5 objective was run.**
- The prototype test is a strong label-free signal for missed polyp when the box cuts the object.
- The missing piece is a label-free decision of when to use it. Edge occupancy fails: on shrunk boxes the frozen
  mask usually stays inside the box (median e on sp0.2 = 0).
- `t5_objective.py` (E1 or the Mamba refiner + w · L_MR) is written but not run and not committed.

Next: pre-check other gates on new held-out images (training images 200–299).

### 2026-12-25 11:30 IST — T4: supervised refiner test

Branch `T4(Supervised-refiner-test)`, folder `diagnostics/`. Report: `diagnostics/T4_REPORT.md`.

**Why this experiment.** T2 showed that direct optimization of Z reaches the correct mask on every prompt; T3 showed
that the label-free terms do not point there. T4 checks the refiner with a correct per-image signal: does the Mamba
refiner reach what direct optimization reaches? It also checks whether the refiner can copy the exact T2 correction,
whose rank (72–122) exceeds the ≤ 33 dimensions of a refiner output.

**The experiment.** The 250 T2 cases. Adam lr 5 × 10⁻³, 100 fixed steps, variable reset per image.

| Arm ID (variable / signal) | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| direct / mask | — | Z with the GT mask loss | GT mask | Z | 100 fixed | nothing |
| mamba / mask | direct / mask | E9 refiner + LayerNorm | GT mask | φ (76,448) | 100 fixed | nothing |
| mamba_original / mask | mamba / mask | E9 refiner, no LayerNorm | GT mask | φ | 100 fixed | nothing |
| linear / mask | mamba / mask | linear refiner + LayerNorm | GT mask | φ (76,120) | 100 fixed | nothing |
| refiners / latent | the same refiner / mask | copy the T2 embedding | Z* | φ | 100 fixed | nothing |

Legend: mask signal L = BCE(P, G) + 1 − 2ΣPG/(ΣP + ΣG); latent signal L = ‖𝒲(Ẑ) − 𝒲(Z*)‖²/‖𝒲(Z*) − 𝒲(Z⁰)‖²,
e_lat = √L. Rule (fixed before the run): mamba / mask reaches Dice ≥ 95 on every prompt within 100 steps.

**Results.** Frozen 78.59 (sp0.2 37.57).

| Arm | Step 10 mean | Step 10 sp0.2 | Step 100 mean | Step 100 sp0.2 | Gain over frozen (step 100) |
|---|---|---|---|---|---|
| direct / mask | 93.43 | 76.72 | 98.08 | 98.08 | +19.49 |
| mamba / mask | 96.35 | 91.34 | 98.07 | 98.05 | +19.48 |
| mamba_original / mask | 95.03 | 85.33 | 98.07 | 98.05 | +19.48 |
| linear / mask | 96.87 | 93.85 | 98.06 | 98.01 | +19.47 |
| mamba / latent | 80.79 | 41.20 | 89.55 | 63.54 | +10.96 |
| mamba_original / latent | 79.57 | 39.08 | 87.40 | 55.16 | +8.81 |
| linear / latent | 81.05 | 42.21 | 85.14 | 48.98 | +6.55 |

Paired, mask signal, step 10: mamba − direct +2.93 [+2.48, +3.34]; linear − direct +3.44 [+2.99, +3.90].
Step 100: all within −0.02 of direct.

Answer: **the refiner learns the correction** (rule passes).
- With the mask signal every refiner reaches the direct ceiling, faster than direct.
- The unchanged E9 refiner also learns it, more slowly at the start.
- No refiner copies the exact T2 latent (e_lat 0.61–0.78), but each finds another correction with the same mask.
- Mamba has no advantage over linear with the useful signal; it copies the latent target better (89.55 against 85.14).

In the outcome table of the five-test plan: "both improve". The refiner and the latent are capable; the objective
is the bottleneck. Next: T5, a label-free term that separates missed foreground from background.

### 2026-12-25 10:43 IST — T3: loss direction analysis

Branch `T3(Loss-direction-analysis)`, folder `diagnostics/`. Report: `diagnostics/T3_REPORT.md`.

**Why this experiment.** T1 (the refiner can carry a correction) and T2 (the decoder can give the correct mask from
some embedding) left one link of architecture → latent → objective untested: do the label-free terms push the
embedding toward the needed correction, and do they conflict?

**The experiment.** The 250 T2 cases (BKAI training images 0–49, 5 prompts, seed 0). Each term's gradient g at Z⁰ with
respect to Z. Terms: kl_s, dcr_s (E1); kl_w, dcr_w (E4, w_s = ¼); em (weight 10⁻⁴); rseg (weight 3); the objectives
E1, E4, E18. References: gt (BCE + Dice on GT) and oracle (Z* − Z⁰, Z* from T2).
- cos_o = cos(−g, Z* − Z⁰); cos_gt = cos(g, g_gt).
- 2% step: Z_s = Z⁰ − ηg, η = 0.02‖Z⁰‖/‖g‖; dP = P(Z_s) − P⁰ averaged over missed (dP_fn), extra (dP_fp) and correct
  (dP_tp) pixels.
- Rule (fixed before the run): useful if cos_o > 0 in ≥ 60% of cases and dP_fn > dP_fp.

**Results.**

| Term | cos_o | Cases cos_o > 0 | cos_gt | dP_fn | dP_fp | Rule |
|---|---|---|---|---|---|---|
| gt (reference) | +0.109 | 100% | 1 | +0.139 | −0.186 | — |
| E1 | −0.036 | 5% | +0.016 | +0.018 | +0.026 | fails |
| kl_s | −0.001 | 44% | 0.000 | 0.000 | 0.000 | fails |
| dcr_s | −0.039 | 6% | 0.000 | −0.003 | −0.002 | fails |
| em | +0.042 | 70% | +0.210 | +0.151 | +0.140 | fails |
| E4 | −0.003 | 11% | +0.008 | +0.010 | +0.014 | fails |
| kl_w | 0.000 | 42% | 0.000 | 0.000 | 0.000 | fails |
| dcr_w | −0.006 | 6% | 0.000 | 0.000 | −0.001 | fails |
| rseg | +0.055 | 75% | +0.280 | +0.103 | +0.087 | fails |
| E18 | +0.012 | 69% | +0.137 | +0.054 | +0.048 | fails |

Legend: terms as above. Conflicts (mean gradient cosine): kl_s|dcr_s +0.12, kl_w|dcr_w +0.41, dcr_s|em 0.00,
dcr_w|rseg 0.00.

Answer: **no label-free term gives a useful direction; the objective is the broken link.**
- KL and DCR are blind to the mask: orthogonal to the GT gradient, no effect on P, and independent of the box.
- DCR dominates the E1 gradient (0.029 of 0.030) and points away from the oracle in 94% of cases.
- em and rseg move the mask, but they grow it on missed and extra pixels alike.
- On sp0.2, em, rseg and E18 are orthogonal to the oracle; E1 points away from it (−0.051).
- The terms do not conflict; the signal for the missed region is missing.

Next: T4 (does the refiner learn a supervised correction?), then T5 (a term that separates missed foreground from
background).

### 2026-12-25 10:40 IST — T2: oracle latent optimization

Branch `T2(Oracle-latent-optimization)`, folder `diagnostics/`. Report: `diagnostics/T2_REPORT.md`.

**Why this experiment.** T1 showed that the refiner can carry a correction when the signal is correct. T2 checks the
second link (the latent): can the frozen MedSAM decoder give the correct mask from some embedding, for every box
type, also when much of the polyp lies outside a shrunk box? It also measures the size, spread and rank of the
needed correction, because T1 found that a refiner correction lies in a ≤ 33-dimensional subspace per position.

**The experiment.** BKAI training images 0–49, 5 prompts, seed 0 (250 cases). Adam lr 5 × 10⁻³, 100 fixed steps.

| Arm ID | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| oracle_kn | frozen | Z optimized with BCE + Dice on GT; magnitude preservation (as the method) | GT mask | Z (1,048,576) | 100 fixed | nothing |
| oracle_free | oracle_kn | no magnitude preservation | GT mask | Z | 100 fixed | nothing |

Legend: frozen = MedSAM without adaptation on the same cases. GT = ground truth (diagnostic only).

- FN% = 100|G \ M|/|G|, FP% = 100|M \ G|/|G|, FN_out% = missed pixels outside the box, as % of |G|.
- d_rel = mean_i ‖Ẑ_i − Z⁰_i‖/‖Z⁰_i‖. dU = 𝒲(Ẑ) − 𝒲(Z⁰) (1024 positions × 1024 values); rank90 = singular
  values holding 90% of its energy; share_in = energy share inside the GT region; region_frac = position share inside.
- Rule (fixed before the run): the latent can carry the correction if oracle_kn reaches Dice ≥ 95 on every prompt.

**Results** (oracle_kn; oracle_free within 0.8 points at every step):

| Step | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over frozen |
|---|---|---|---|---|---|---|---|
| 0 (frozen) | 97.27 | 97.11 | 92.25 | 68.75 | 37.57 | 78.59 | — |
| 10 | 98.05 | 98.04 | 98.01 | 96.31 | 76.73 | 93.43 | +14.84 |
| 25 | 98.07 | 98.07 | 98.06 | 97.99 | 97.42 | 97.92 | +19.33 |
| 100 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 | 98.08 | +19.49 |

| Prompt | FN_out% frozen → step 100 | d_rel | rank90 | share_in |
|---|---|---|---|---|
| pp | 0.23 → 0.22 | 0.13 | 85 | 0.21 |
| lp0.2 | 0.00 → 0.00 | 0.21 | 122 | 0.11 |
| sp0.1 | 19.65 → 1.57 | 0.36 | 88 | 0.05 |
| sp0.2 | 51.17 → 2.01 | 0.50 | 72 | 0.05 |

Legend: region_frac = 0.053 for all prompts.

Answer: **the latent can carry the correction** (rule passes on every prompt).
- Every prompt reaches 98.08 with the same errors (FN 2.1%, FP 1.7%): a resolution limit of the decoder output.
- The box does not limit the mask: the embedding recovers the half of the polyp outside an sp0.2 box.
- Shrunk boxes need a large change (d_rel 0.50); 10 steps (d_rel 0.20) give only 76.73 on sp0.2.
- Magnitude preservation does not limit the correction.
- The Adam oracle correction is spread over the whole grid (share_in = region_frac) and has rank90 72–122, above the
  ≤ 33 dimensions of a refiner correction. Other corrections give the same mask, so T4 tests whether the refiner
  finds one.

Next: T3 compares the gradient of each label-free loss term with this oracle direction.

### 2026-12-25 10:23 IST — T1: architecture compatibility of the refiner

Branch `T1(Mamba-architecture-compatibility)`, folder `diagnostics/`. Report: `diagnostics/T1_REPORT.md`.

**Why this experiment.** H2 and Option 2 showed that the label-free losses give the refiner no useful signal. Before
a new loss is designed, T1 checks the first link of the chain architecture → latent → objective: given a correct
signal, does the refiner pass it to every part, change the embedding, and keep the correction inside one region?
This is Test 1 of the five-test plan (T1 architecture, T2 oracle latent, T3 loss directions, T4 supervised refiner,
T5 new objective).

**The experiment.** BKAI training images 0–49, prompt sp0.2, seed 0 (50 cases). The ground truth is the signal
(diagnostic only).

| Arm ID | Baseline | What changed | Target | What updates | Steps | What carries forward |
|---|---|---|---|---|---|---|
| mamba_original | — | E9 refiner, unchanged | GT mask (B); synthetic correction (C) | φ (76,448) | B: 10; C: 300 | nothing |
| mamba | mamba_original | + LayerNorm on the mixer output | same | φ (76,448) | same | nothing |
| linear | mamba | position-wise linear mixer, hidden 36 | same | φ (76,120) | same | nothing |
| cnn | mamba | 3 × 3 convolution mixer | same | φ (75,840) | same | nothing |
| direct | — | Z itself | GT mask (B) | Z | 10 | nothing |

Legend: φ = refiner weights, reset per image, W_out = 0 at the start. B = Part B, C = Part C below.

- Part A: ‖Y_i‖ = norm of the mixer output at the start.
- Part B: L = BCE(P, G) + 1 − 2ΣPG/(ΣP + ΣG), Adam lr 5 × 10⁻³, 10 steps. Gradient norm of W_out, W_in and the mixer;
  d_rel = mean_i ‖Ẑ_i − Z⁰_i‖ / ‖Z⁰_i‖; Dice at step 10.
- Part C (no decoder): fit R = Ũ − U to dU* by MSE (300 steps). dU*_i = 0.3‖U_i‖v_i inside the GT region S (32 × 32
  grid), 0 outside. *shared*: one unit vector v for all of S; *varied*: one per position.
  e_in = ‖R_S − dU*_S‖/‖dU*_S‖; leak = mean_{i∉S}(‖R_i‖/‖U_i‖)/0.3.
- Rules (fixed before the run): (1) every group has a gradient by step 2; (2) d_rel ≥ 0.5 × direct;
  (3) shared target: e_in ≤ 0.3 and leak ≤ 0.1 in ≥ 90% of cases.

**Results.** Frozen Dice on these cases: 37.57.

| Arm | ‖Y‖ at start | Grad W_in, step 2 | d_rel, step 10 | Dice, step 10 | Gain over frozen | Shared e_in / leak | Rule 3 | Varied e_in |
|---|---|---|---|---|---|---|---|---|
| mamba_original | 0.010 | 0.036 | 0.42 | 85.16 | +47.59 | 0.002 / 0.002 | 100% | 0.33 |
| mamba | 0.010 | 2.31 | 0.96 | 91.50 | +53.93 | 0.018 / 0.007 | 100% | 0.60 |
| linear | 0.649 | 0.59 | 0.94 | 93.77 | +56.20 | 0.140 / 0.098 | 80% | 0.78 |
| cnn | 0.156 | 1.59 | 0.92 | 92.69 | +55.12 | 0.149 / 0.021 | 94% | 0.88 |
| direct | — | — | 0.20 | 76.73 | +39.16 | — | — | — |

Legend: arms as above. Gain in Dice points over frozen MedSAM, same cases. Varied e_in = error on the varied target.

Answer: **compatible** (rules 1–3 pass for mamba).
- At step 1 only W_out gets a gradient (W_out = 0 blocks the rest). From step 2 all parts learn. Without LayerNorm
  the signal to W_in is 64 times weaker.
- With a correct signal, every refiner moves the embedding further than direct optimization in 10 steps.
- Mamba keeps a correction inside the region best (0.7% leak; linear about 10%).
- Limit: no refiner can make a different correction at every position (varied e_in 0.33–0.88). Each correction lies
  in a ≤ 33-dimensional subspace per position (the d = 32 output of W_out).

Next: T2 measures the correction the decoder needs (oracle optimization of Z), including its rank.

### 2026-12-22 16:59 IST — Option 2: L1 and L1B

*Entry written 2026-12-25.*

**Why this experiment.** The loss pre-checks (entry below) passed only candidate B, the geometric-view consistency
loss. Option 2 tests whether B adds to CEB on the test set, before any other candidate gets GPU time.

**The experiment.** Worktree `WaveletMambaTTA_losses/L`, script `losscheck/run_option2.sh`. The variable is Z (as E1),
Adam lr 2 × 10⁻³, adaptive stop (≤ 100 steps).
- L1 = CEB only: β L_KL + L_DCR + λ L_EM (= E1).
- L1B = CEB + w · L_B, L_B = BCE(P, m̄_B); m̄_B = mean of 5 masks (original, horizontal flip, vertical flip, both flips,
  1.25× zoom-out), each mapped back to the original image.
1. Sweep w ∈ {0.1, 1, 10, 100} on BKAI training images 0–49 (pp, lp0.2, sp0.2, seed 0).
2. Choose w with the highest mean Dice of those three prompts (rule fixed before the run).
3. Run L1 and L1B on the BKAI test set (5 prompts, seeds 0, 1, 2).

**Results.** Weight sweep (training images):

| w | pp | lp0.2 | sp0.2 | Mean | Stop step |
|---|---|---|---|---|---|
| 0.1 | 97.39 | 90.95 | 42.03 | 76.79 | 7.1 |
| 1 | 97.21 | 92.35 | 36.58 | 75.38 | 14.0 |
| 10 | 97.02 | 92.52 | 36.47 | 75.34 | 15.0 |
| 100 | 97.00 | 92.53 | 36.54 | 75.36 | 15.1 |

Chosen: w = 0.1 (the lowest value of the grid).

Test set:

| Prompt | L1 | L1B | Gain (L1B − L1) | 95% CI |
|---|---|---|---|---|
| pp | 96.88 | 96.90 | +0.01 | [−0.01, +0.04] |
| lp0.1 | 96.17 | 96.36 | +0.19 | [+0.07, +0.33] |
| lp0.2 | 88.92 | 89.24 | +0.32 | [−0.24, +0.91] |
| sp0.1 | 80.15 | 78.05 | −2.10 | [−2.75, −1.43] |
| sp0.2 | 47.51 | 43.84 | −3.66 | [−4.36, −3.01] |
| Mean | 81.92 | 80.88 | −1.05 | [−1.29, −0.81] |

Legend: L1, L1B as above. Gain in Dice points, paired by image; CI = paired bootstrap over images.

Answer: no. B lowers the mean Dice by 1.05 points. It blocks the growth of the mask on shrunk boxes, because its
target misses the same polyp region (pre-check: shared FN 95.9% on sp0.2). Every larger weight lowered sp0.2 further.
Files: `losscheck/results/test_L1_*.csv`, `test_L1B_*.csv`, `tune_L1B_*.csv` (L worktree, not committed).

### 2026-12-22 10:30 IST — Loss pre-checks (candidates A–D)

Motive: H2 showed that the guidance signal is the limit. The pre-checks test, before any training, whether the
candidate losses carry a signal that the frozen model's errors do not already contain.
Data: BKAI training images 0–99 × 5 prompts = 500 cases. Report: `losscheck/PRECHECK_REPORT.md` (branch L).

Equations: shared FP = |FP⁰ ∩ FPₖ| / |FP⁰|; shared FN = |FN⁰ ∩ FNₖ| / |FN⁰|; TP kept = |TP⁰ ∩ TPₖ| / |TP⁰|, with ⁰ the
frozen mask and k a view. grad cos = cos(∇_Z L, ∇_Z L_GT) at Z⁰, L_GT = BCE + Dice on the GT mask.

| View family | Shared FP | Shared FN | TP kept | Rule 1 (shared error below photometric, TP kept ≥ 95%) |
|---|---|---|---|---|
| photometric (current second view) | 93.8% | 98.5% | 99.5% | reference |
| A (changed boxes) | 67.4% | 88.4% | 93.9% | fails |
| B (flips, zoom-out) | 67.3% | 92.8% | 96.9% | passes |

| Consensus target | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over frozen (78.56) | 95% CI |
|---|---|---|---|---|---|---|---|---|
| frozen | 97.03 | 96.88 | 91.75 | 69.20 | 37.94 | 78.56 | — | — |
| A | 96.56 | 96.94 | 92.69 | 70.07 | 37.90 | 78.83 | +0.27 | [+0.17, +0.37] |
| B | 97.07 | 97.12 | 92.40 | 70.33 | 37.30 | 78.84 | +0.28 | [+0.04, +0.53] |
| D | 96.78 | 97.09 | 92.73 | 70.40 | 37.56 | 78.91 | +0.35 | [+0.20, +0.51] |

| Loss | grad cos, all prompts | Cases with cos > 0 |
|---|---|---|
| CEB | 0.013 | 66.2% |
| A | −0.105 | 41.0% |
| B | 0.056 | 52.4% |
| C | −0.189 | 31.6% |
| D | 0.052 | 53.6% |

Legend: A–D and CEB as in "Arms added after the plan". Consensus = the candidate's target mask, thresholded at 0.5.

Answer:
- Only B passes rule 1.
- The consensus targets beat frozen by only +0.27 to +0.35 points, and none improves sp0.2.
- With shrunk boxes, every view repeats 95–96% of the missed pixels (sp0.2).
- The gradient signs depend on the prompt. C points away from the GT direction in 68.4% of cases.

Next: Option 2 (L1, L1B).

### 2026-12-21 — H3: equal-condition check of the Mamba refiner

Motive: the diagnostic fixed the early stop of E9. With equal start, LayerNorm, parameter budget and lr, does the
Mamba scan beat refiners without one? Objective as E9 (label-free). Report: `novelty/REPORT.md` (branch H3).

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over E0 (78.72) | Stop step |
|---|---|---|---|---|---|---|---|---|
| E9 | 96.64 | 96.52 | 90.38 | 71.58 | 38.57 | 78.74 | +0.02 | 3.2 |
| H3 mamba_shuffled | 96.51 | 96.41 | 91.16 | 75.65 | 39.40 | 79.83 | +1.11 | 18.9 |
| H3 mamba | 96.52 | 96.41 | 91.23 | 75.91 | 39.65 | 79.94 | +1.23 | 18.5 |
| H3 mamba_local | 96.52 | 96.39 | 91.13 | 76.24 | 39.66 | 79.98 | +1.27 | 18.8 |
| H3 linear | 96.56 | 96.44 | 91.29 | 76.51 | 39.85 | 80.13 | +1.41 | 20.5 |

| Comparison | Difference | 95% CI |
|---|---|---|
| H3 mamba − H3 linear | −0.19 | [−0.27, −0.10] |
| H3 mamba − H3 mamba_local | −0.04 | [−0.09, +0.01] |
| H3 mamba − H3 mamba_shuffled | +0.12 | [+0.07, +0.16] |
| H3 mamba − E9 | +1.21 | [+1.00, +1.42] |

Legend: arms as in "Arms added after the plan"; all at lr 5 × 10⁻³. Stop step = mean adaptive stop step.

Answer: not supported. The linear refiner is 0.19 points better. LayerNorm raises every refiner by about the same
amount. All stay below E1 (81.93).

### 2026-12-21 — H2: guidance check

Motive: if the refiner can represent the correction (diagnostic: 97.96 with GT), is the label-free target the limit?
Only the target changes. Report: `novelty/REPORT.md` (branch H2). Frozen Dice on these 150 cases: 75.69.

| Variable | Guidance | Step 3 | Step 25 | Step 100 | Gain at step 100 |
|---|---|---|---|---|---|
| mamba | own | 76.03 | 76.43 | 76.79 | +1.10 |
| mamba | second_view | 76.02 | 76.43 | 76.85 | +1.16 |
| mamba | corrected | 76.27 | 78.32 | 82.66 | +6.97 |
| mamba | ground_truth | 84.79 | 97.82 | 98.07 | +22.38 |
| direct | second_view | 76.81 | 77.15 | 67.88 | −7.81 |
| direct | corrected | 80.86 | 96.22 | 91.24 | +15.55 |
| direct | ground_truth | 83.57 | 97.85 | 98.08 | +22.39 |

| Comparison (step 100) | mamba | 95% CI |
|---|---|---|
| corrected − second_view | +5.81 | [+4.55, +7.15] |
| second_view − own | +0.06 | [−0.11, +0.22] |

Frozen model: the second view repeats 98.9% of the missed pixels and 94.9% of the extra pixels; grad cos between the
label-free loss and the GT loss = 0.0035.

Legend: guidances and variables as in "Arms added after the plan". Gain = Dice − frozen Dice.

Answer: the label-free objective does not carry enough information. The same loss form with a correct target gains
+5.81 points. The second view adds nothing over the image's own embedding.

### 2026-12-21 — H1: spatial dependency check

Motive: Stage II assumed that a correction needs context from other positions. Refiners trained with GT across images
test this without the label-free loss. Report: `novelty/REPORT.md` (branch H1). 3 training seeds.

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over H1 frozen (78.72) |
|---|---|---|---|---|---|---|---|
| H1 frozen | 96.64 | 96.52 | 90.30 | 71.44 | 38.68 | 78.72 | — |
| H1 linear | 96.15 | 96.19 | 95.54 | 95.61 | 93.90 | 95.48 | +16.76 |
| H1 cnn | 96.14 | 96.10 | 95.44 | 95.68 | 94.02 | 95.48 | +16.76 |
| H1 mamba_local | 96.20 | 96.21 | 95.42 | 95.63 | 93.91 | 95.47 | +16.76 |
| H1 mamba | 96.01 | 96.04 | 95.37 | 95.57 | 94.02 | 95.40 | +16.68 |
| H1 mamba_shuffled | 96.02 | 96.03 | 95.33 | 95.60 | 93.96 | 95.39 | +16.67 |

H1 mamba − H1 mamba_local = −0.07, CI [−0.17, +0.01] (rule: above 0).

Legend: arms as in "Arms added after the plan". These arms use labels; they are not comparable with the label-free arms.

Answer: not supported. Each position already holds what its correction needs. A position-only refiner with GT
training raises sp0.2 from 38.68 to 93.90, so the embedding is not the limit.

### 2026-12-21 11:16 IST — Mamba diagnostic (branch E9)

Motive: E9 equals E0. Find out why before Stage III is interpreted. 20 training images, sp0.2, 100 fixed steps.
Files: `results/E9/mamba_diagnostic/` (branch E9). E0 Dice on these images: 39.42.

| Arm | Dice, label-free | Gain over E0 | Dice, GT loss |
|---|---|---|---|
| `Z` | 59.06 | +19.64 | 98.01 |
| `lowrank` | 47.64 | +8.22 | not run |
| `mamba_ln` | 44.51 | +5.09 | not run |
| `linear` | 44.01 | +4.59 | not run |
| `mamba` | 42.50 | +3.07 | 97.96 |

Legend: arms as in "Arms added after the plan". Label-free = the E9 objective; GT loss = BCE + Dice on GT.

Answer:
- The refiner can represent the correction (97.96 with GT).
- The Mamba output is weak at the start (norm 0.013, linear 0.63), so the adaptive stop ends the run after about 3 steps.
- LayerNorm on the output adds 2.0 points; the scan shows no benefit (`mamba_ln` ≈ `linear`).

Next: H1–H3.

### 2026-12-14 15:10 IST — Stage III: E10–E18

Baseline E9 (= E14). Objectives in Section 3.

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over E9 (78.74) |
|---|---|---|---|---|---|---|---|
| E10 (LL only) | 0.00 | 0.00 | +0.02 | −0.05 | −0.08 | 78.71 | −0.02 |
| E11 (LH only) | 0.00 | +0.01 | −0.08 | −0.14 | +0.13 | 78.72 | −0.02 |
| E12 (HL only) | 0.00 | +0.01 | −0.08 | −0.14 | +0.12 | 78.72 | −0.02 |
| E13 (HH only) | 0.00 | +0.01 | −0.08 | −0.14 | +0.11 | 78.72 | −0.02 |
| E15 (reliable KL) | 0.00 | 0.00 | 0.00 | +0.01 | 0.00 | 78.74 | 0.00 |
| E16 (reliable DCR) | 0.00 | 0.00 | 0.00 | +0.01 | 0.00 | 78.74 | 0.00 |
| E17 (L_RSEG) | +0.04 | +0.01 | +0.21 | +3.09 | +3.43 | 80.09 | +1.35 |
| E18 (complete) | +0.04 | +0.01 | +0.21 | +3.10 | +3.41 | 80.09 | +1.35 |

The prompt columns give the gain over E9 in Dice points. E17 against E0: lp0.1 0.00, lp0.2 +0.29 (CI [+0.11, +0.51]),
so it meets the loose-box target. E18 against E1: sp0.1 −5.48, sp0.2 −5.52.

Answer: no subband question can be answered, because E9 does not change the mask (stop step about 3). Only L_RSEG
changes the result: it extends the runs on shrunk boxes (stop step 6.6–9.0). Next: the Mamba diagnostic.

### 2026-12-14 10:41 IST — Stage II: E5–E9 (and E4t)

Baseline E4t (E4 at its best lr, 5 × 10⁻³). lr sweep on the BKAI training data: `results/E4/tuning_lr.csv`.

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over E4t (82.79) | Gain over E0 (78.72) | Stop step, sp0.2 |
|---|---|---|---|---|---|---|---|---|---|
| E5 (linear) | −0.38 | +0.73 | +5.62 | −9.93 | −13.57 | 79.29 | −3.51 | +0.57 | 19.4 |
| E6 (CNN) | −0.30 | +0.77 | +5.32 | −11.55 | −13.68 | 78.90 | −3.89 | +0.19 | 6.3 |
| E7 (low-rank) | −0.12 | +0.53 | +4.21 | −5.37 | −9.06 | 80.83 | −1.96 | +2.11 | 12.0 |
| E8 (Mamba, 1 scan) | −0.29 | +0.78 | +5.15 | −12.22 | −13.75 | 78.72 | −4.07 | +0.01 | 3.0 |
| E9 (Mamba, 4 scans) | −0.30 | +0.77 | +5.22 | −12.12 | −13.86 | 78.74 | −4.06 | +0.02 | 3.7 |

The prompt columns give the gain over E4t in Dice points. Fixed-step check of E4t on training data
(`results/E4/fixed_steps.csv`): lp0.2 falls from 88.7 (10 steps) to 55.4 (100 steps); sp0.2 rises from 45.9 to 56.5.

Answer: no. Every refiner is below direct refinement. E8 and E9 stop after about 3 steps and leave the mask
unchanged. The positive lp0.2 columns come from E4t's loss on loose boxes, not from a refiner gain.

### 2026-12-14 10:05 IST — Stage I: E1w, E2, E3, E4 (and E4t)

Baseline E1.

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean | Gain over E1 (81.93) |
|---|---|---|---|---|---|---|---|
| E1w | +0.02 | −0.14 | −1.04 | +0.85 | +0.67 | 82.00 | +0.07 |
| E2 | −0.02 | +0.04 | +0.29 | −0.05 | −0.39 | 81.90 | −0.03 |
| E3 | −0.01 | −0.03 | +0.02 | +0.34 | +0.04 | 82.00 | +0.07 |
| E4 | −0.02 | +0.03 | +0.19 | +0.22 | −0.34 | 81.95 | +0.02 |
| E4t | +0.05 | −0.43 | −3.77 | +3.54 | +4.92 | 82.79 | +0.86 |

The prompt columns give the gain over E1 in Dice points.

Answer: no. The wavelet objective changes the result by less than 0.1 point on average, and the change of variable
alone (E1w) is as large. E4t gains on shrunk boxes but loses 3.77 points on lp0.2 (CI [−5.21, −2.56]), so it fails the
rule "no prompt more than 0.5 below E1". Next: Stage II, with E4t as the direct baseline.

### 2026-12-14 10:04 IST — Stage 0: E0 and E1

| Arm | pp | lp0.1 | lp0.2 | sp0.1 | sp0.2 | Mean |
|---|---|---|---|---|---|---|
| E0 | 96.64 | 96.52 | 90.30 | 71.44 | 38.68 | 78.72 |
| E1 | 96.88 | 96.17 | 88.93 | 80.15 | 47.50 | 81.93 |
| Gain (95% CI) | +0.24 [+0.16, +0.35] | −0.35 [−0.51, −0.22] | −1.37 [−2.02, −0.71] | +8.71 [+7.84, +9.64] | +8.82 [+8.08, +9.57] | +3.21 |

Answer: E1 reproduces the stored CBES rows on every prompt. Its gain comes from shrunk boxes; it loses 0.35–1.37
points on loose boxes. Next: Stage I.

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
