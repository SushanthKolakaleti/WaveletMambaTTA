# WaveletMambaTTA

**Updated:** 2026-12-13 14:35 IST

Journal extension of CEB-MedSAM: wavelet-based probabilistic latent refinement with selective
state-space modeling, for test-time segmentation with frozen medical foundation models.
Source: the deck `MedSAM Extension.pdf` (92 slides, December 2026). Target: Medical Image Analysis.

**Question.** CEB-MedSAM refines every embedding value directly, in the spatial domain. Can a
structured, frequency-aware refinement of the embedding do better, also with loose boxes?

**Status.** Prerequisites done. No experiment has run yet. See `experiments.md`.

## Method in one paragraph

The frozen image encoder runs twice per image: on x and on the augmented view x' = clip(g·x^q, 0, 1).
A single-level Haar DWT splits each embedding into four subbands (U^s from Z^0, V^s from Z').
A zero-initialized Mamba refiner g_φ (about 76 K parameters) reads the four subbands and adds a
residual R^s to each. The objective has three parts: one CEB per subband (KL compression and dense
contrastive refinement, DCR), and a segmentation term. Gradients reach only φ. The inverse DWT,
the original position norms and the frozen mask decoder give the mask. φ is reset for every image.
Equations and code locations: `architecture.md`.

## Layout

| Path | Content |
|---|---|
| `wmtta/backbones/` | Common frozen-backbone interface. `medsam.py` works. `sam_med2d.py` and `medsam2.py` are stubs with setup steps. |
| `wmtta/modules/` | Haar DWT/IDWT, vMF sampler, selective scan, Mamba block, 4-direction scan, refiners (Mamba, linear, CNN, low-rank) |
| `wmtta/losses/` | Spatial and subband KL, DCR, foreground entropy, reliable segmentation loss, reliability score |
| `wmtta/adaptation/` | Variables (frozen, spatial Z, wavelet U, module φ), augmented view, adaptive stopping, the adaptation loop (`engine.py`) |
| `wmtta/datasets/` | BKAI, Fundus (DoFE), SCGM; box prompts pp / lp / sp / dp |
| `wmtta/evaluation/` | Dice, IoU, ASD, HD95, ECE, Brier |
| `configs/base.yaml` | Starting configuration of the deck (not tuned) |
| `configs/arms/<ID>.yaml` | One file per arm, E0–E18 and the control E1w |
| `experiments/run.py` | Run one arm on one dataset |
| `experiments/summarize.py` | Per-prompt table, Dice gain against a baseline run, bootstrap CI, Wilcoxon p |
| `experiments/efficiency.py` | Parameters, time per step, peak GPU memory |
| `experiments/check_setup.py` | Prerequisite checks on real MedSAM embeddings |
| `tests/` | Unit tests: `python -m pytest -q tests` |
| `results/<ID>/` | Tracked summary tables of finished runs (raw `outputs/` is not tracked) |
| `experiments.md` | Arm registry and the experiment journal, newest first |
| `architecture.md` | Equations of the deck and the code that implements each one |

## Setup

```bash
scripts/link_assets.sh          # links datasets/, checkpoints/medsam_vit_b.pth, third_party/MedSAM
python -m pytest -q tests        # 58 tests, CPU
python experiments/check_setup.py --repro 3 --e12 ../LatentCompression/outputs/e12_bkai/results.csv
```

## Commands

```bash
python experiments/run.py --arm E0 --dataset bkai
python experiments/run.py --arm E1 --dataset bkai
python experiments/summarize.py outputs/E1_medsam_bkai --baseline outputs/E0_medsam_bkai
```

`--set key=value` changes one setting for a run (for example `--set lr=1e-3`). Give such a run its own `--tag`.
`--resume` continues a run after a crash or a reboot.

## Branch workflow

- `main` holds the shared framework and every arm configuration.
- Each experiment runs on its own branch from `main`: `exp/<ID>-<slug>`.
- On the branch: run the arm, copy `outputs/<run>/summary.csv` and `config.json` into `results/<ID>/`, and add the journal entry to `experiments.md`.
- A code fix that every arm needs goes to `main` first. Then merge `main` into the open experiment branches.
- Order: BKAI first, then Fundus and SCGM. Stage II starts after Stage I is validated. Stage III starts after Stage II is validated.

| Branch | Arm | Stage |
|---|---|---|
| `exp/E0-frozen` | E0 | I |
| `exp/E1-ceb-medsam` | E1 | I |
| `exp/E1w-wavelet-variable` | E1w | I (control) |
| `exp/E2-wkl-sdcr` | E2 | I |
| `exp/E3-skl-wdcr` | E3 | I |
| `exp/E4-wkl-wdcr` | E4 | I, II |
| `exp/E5-linear` | E5 | II |
| `exp/E6-cnn` | E6 | II |
| `exp/E7-lowrank` | E7 | II |
| `exp/E8-mamba-uni` | E8 | II |
| `exp/E9-mamba-multi` | E9 | II |
| `exp/E10-LL-only` … `exp/E13-HH-only` | E10–E13 | III |
| `exp/E15-reliable-kl` | E15 | III |
| `exp/E16-reliable-dcr` | E16 | III |
| `exp/E17-rseg` | E17 | III |
| `exp/E18-full` | E18 | III |

E14 has the same configuration as E9, so it reuses the E9 results and gets no branch.
Backbones (SAM-Med2D, MedSAM2), prompt robustness (loose and displaced levels) and efficiency get
their own branches after Stage III.

## Sources

| Paper | What we use |
|---|---|
| CEB-MedSAM (our conference paper, `../LatentCompression`) | vMF modeling, CEB, DCR, entropy term, adaptive stopping, E1 |
| Chen et al., DAL-CRF (ICCV 2025) | Direct latent refinement, prompt protocol, entropy term |
| Fischer, The Conditional Entropy Bottleneck (Entropy 2020) | CEB |
| Lee et al., Compressive Visual Representations (NeurIPS 2021) | vMF encoders, κ values |
| Gu and Dao, Mamba (arXiv 2312.00752) | Selective state-space block |
| Liu et al., VMamba (NeurIPS 2024) | Four-direction 2-D scan |
