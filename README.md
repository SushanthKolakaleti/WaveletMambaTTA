# WaveletMambaTTA

**Updated:** 2026-12-14 10:35 IST

Journal extension of CEB-MedSAM: wavelet-based probabilistic latent refinement with selective
state-space modeling, for test-time segmentation with frozen medical foundation models.
Source: the deck `MedSAM Extension.pdf` (92 slides, December 2026). Target: Medical Image Analysis.

## Purpose

A medical segmentation foundation model (MedSAM) gets one test image and a box, and gives a mask.
The mask gets worse when the image looks different from the training data or when the box is
inaccurate. Test-time adaptation improves the mask of that one image without labels, without the
training data and without changing any model weight.

The conference method, CEB-MedSAM, does this by optimizing the image embedding Z directly: all
1,048,576 values, each along its own gradient. It still falls 0.9–2.3 Dice points below MedSAM with
loose boxes. This project tests three extensions, one at a time:

1. **Frequency-domain refinement.** Split the embedding into Haar wavelet subbands and apply the CEB objective inside each subband.
2. **Structured latent optimization.** Let a small, zero-initialized Mamba module (about 76 K parameters) generate the corrections, instead of optimizing every embedding value.
3. **Reliable segmentation guidance.** Weight unreliable coefficients down, and keep the pixels that two views agree on, to cope with loose boxes.

**Question.** Can a structured, frequency-aware refinement of the embedding beat CEB-MedSAM, also with loose boxes?

**Status.** The setup checks passed (`experiments.md`, journal). The BKAI runs of E0–E18 are running
on the experiment branches (see "Branches and experiment folders").

## Method in one paragraph

The frozen image encoder runs twice per image: on x and on the augmented view x' = clip(g·x^q, 0, 1).
A single-level Haar DWT splits each embedding into four subbands (U^s from Z^0, V^s from Z').
A zero-initialized Mamba refiner g_φ reads the four subbands and adds a residual R^s to each.
The objective has three parts:
- a CEB objective per subband, made of KL compression and dense contrastive refinement (DCR);
- a segmentation term;
- only φ receives gradients.

The inverse DWT, the original position norms and the frozen mask decoder give the mask. φ is reset
for every image. Equations and the code of each one: `architecture.md`.

## Project structure

```
WaveletMambaTTA/
├── README.md, architecture.md, experiments.md, requirements.txt, .gitignore
├── configs/        settings: base.yaml + one file per experiment arm
├── wmtta/          the method (Python package)
│   ├── backbones/  frozen foundation models
│   ├── modules/    wavelet transform, vMF, Mamba, scans, refiners
│   ├── losses/     CEB terms, segmentation terms, reliability
│   ├── adaptation/ the test-time loop and its variables
│   ├── datasets/   code that reads the datasets and makes box prompts
│   └── evaluation/ metrics
├── experiments/    scripts to run, summarize and check
├── tests/          unit tests
├── scripts/        setup script
├── results/        tracked results of finished experiments
└── (local only, ignored by git) datasets/, checkpoints/, third_party/, outputs/
```

### Top-level files

| File | What it does |
|---|---|
| `README.md` | This file: purpose, structure, setup, commands, branches |
| `architecture.md` | Every equation of the method, with the file and function that implements it, and the design decisions the deck leaves open |
| `experiments.md` | The experiment plan: protocol, decisions, arm registry, what each experiment does, the stages and their pass rules, run order, and the journal of results (newest first) |
| `requirements.txt` | Python packages. The MedSAM code comes from `third_party/` |
| `.gitignore` | Keeps the data, weights, external code, raw outputs and caches out of git. The patterns start with `/`, so only the top-level folders are ignored, never the code in `wmtta/datasets/`. |

### `configs/`: what each experiment runs

| File | What it does |
|---|---|
| `base.yaml` | Shared settings: backbone, seeds, prompts per dataset, κ_e and κ_b, β, subband weights, λ, α, learning rate, stopping rule, refiner sizes. These are the starting values of the deck. |
| `arms/<ID>.yaml` (E0–E18, E1w) | One file per experiment. It overrides only what that experiment changes: the variable (`none`, `spatial`, `wavelet`, `module`), the CEB terms (`spatial` or `wavelet`), the segmentation term (`entropy` or `reliable`), the reliability switches, the refiner type, and the subbands that get a correction. |

### `wmtta/backbones/`: the frozen models

| File | What it does |
|---|---|
| `base.py` | The common interface every model follows: `preprocess`, `encode` (image → embedding), `box_transform`, `decode_logits` (embedding + box → mask logits), `native_prob` (logits → probability at image size) |
| `medsam.py` | Frozen MedSAM ViT-B (embedding 256 × 64 × 64). Works. |
| `sam_med2d.py` | SAM-Med2D: placeholder that lists the code and weights it needs |
| `medsam2.py` | MedSAM2: placeholder that lists the code, the weights and the design note on its high-resolution features |
| `__init__.py` | `build_backbone(name)` picks the model by name |

### `wmtta/modules/`: the building blocks

| File | What it does |
|---|---|
| `wavelet.py` | Single-level orthonormal Haar DWT and its inverse, for every channel: embedding → LL, LH, HL, HH, and back. The reconstruction is exact. |
| `vmf.py` | von Mises–Fisher tools: the sampler (Wood 1994) and the mean resultant length A_C(κ), copied from CEB-MedSAM |
| `selective_scan.py` | The selective state-space recurrence h_t = Ā_t h_{t−1} + B̄_t u_t, y_t = C_t h_t + D u_t, solved with a parallel scan |
| `mamba.py` | One Mamba block in plain PyTorch, with the standard mamba-ssm layer layout (9,856 parameters for d = 32). It uses the `mamba_ssm` CUDA block if that package is installed and asked for. |
| `multidirectional_scan.py` | Reads the 2-D subband grid as 1-D sequences in 4 orders (rows forward and back, columns forward and back), runs one shared model, restores each order and averages them |
| `mamba_refiner.py` | The refiners g_φ: joint subband vector (4C) → 32 → mixer → 4C residuals, with the last layer at zero. The mixer is Mamba (E8, E9), linear (E5) or a 3 × 3 convolution (E6). Also holds the low-rank refiner (E7). |

### `wmtta/losses/`: the loss terms

| File | What it does |
|---|---|
| `wavelet_kl.py` | Compression term: KL between the forward vMF (moves with the variable) and the backward vMF (fixed, from the augmented view), spatial or per subband, optionally weighted by reliability |
| `wavelet_contrastive.py` | Dense contrastive refinement: InfoNCE over positions, where a sample must match its own position of the augmented view better than all other positions. Optionally weighted. |
| `foreground_entropy.py` | Foreground entropy L_EM, kept from the conference method |
| `reliability.py` | Reliability score r_i^s = 2ab/(a² + b² + ε) of each subband coefficient, and the mask of near-zero coefficients that are excluded |
| `reliable_segmentation.py` | Cross-view reliable foreground and background sets, from the two frozen predictions, and the loss L_RSEG |

### `wmtta/adaptation/`: the test-time loop

| File | What it does |
|---|---|
| `engine.py` | The loop of Algorithm 1: build the variable, compute the CEB and segmentation terms, take an Adam step, decode, check stopping, return the mask, the stop step and how far the embedding moved |
| `direct_latent.py` | Variables without a module: the frozen embedding (E0) and the embedding Z itself (E1–E4) |
| `wavelet_latent.py` | The Haar coefficients U as variables (control E1w) |
| `mamba_latent.py` | The module variable: Ũ = U + g_φ(U), Z̃ = 𝒲⁻¹(Ũ). φ starts from the same seeded initialization for every image. |
| `views.py` | The augmented view x' = clip(g·x^q, 0, 1), with the same random draws as CEB-MedSAM |
| `adaptive_stopping.py` | Stop when the mask changes by less than 1% (IoU ≥ 0.99) three steps in a row, or at 100 steps |

### `wmtta/datasets/`: reading the data (code, not data)

| File | What it does |
|---|---|
| `bkai.py` | Reads the BKAI-IGH NeoPolyp CSV split (test or train), images and polyp masks. One box per polyp. |
| `fundus.py` | Reads Fundus-DoFE Domain1–4, and builds the optic disc and optic cup masks |
| `scgm.py` | Reads the SCGM MRI volumes and gives one axial slice with grey matter at a time |
| `prompts.py` | Box prompts: perfect (pp), loose (lpS), shrunk (spS) and displaced (dpS) |
| `__init__.py` | `get_samples(name, split)` gives (domain, name, image, masks, box function) for each sample |

### `wmtta/evaluation/`

| File | What it does |
|---|---|
| `metrics.py` | Dice, IoU, ASD, HD95, ECE, Brier at the native image size (the branches also add FN% and FP%) |

### `experiments/`: the scripts you run

| File | What it does |
|---|---|
| `run.py` | Runs one arm on one dataset and writes one row per image, prompt and seed to `outputs/<tag>/results.csv`. Options: `--set key=value`, `--limit`, `--prompts`, `--seeds`, `--resume`. |
| `summarize.py` | Per-prompt table of one run and, with `--baseline`, the paired Dice gain with its 95% bootstrap CI and Wilcoxon p |
| `efficiency.py` | Trainable parameters, time per step and peak GPU memory of each arm |
| `check_setup.py` | Setup checks on real MedSAM embeddings: wavelet reconstruction, zero-initialization (every arm starts at the frozen mask), and the E1 reproduction of the conference numbers |

### Other folders

| Folder | What it does |
|---|---|
| `tests/` | Unit tests: wavelet transform, scan, Mamba size, refiners, losses, and every arm on a small fake model. Run `python -m pytest -q tests`. |
| `scripts/link_assets.sh` | Creates the links in `datasets/`, `checkpoints/` and `third_party/` to the copies on this server |
| `results/<ID>/` | The tracked results of one experiment: `REPORT.md`, `results.csv`, `summary_vs_<baseline>.csv`, tuning tables, `config.json`. Each experiment branch adds its own folder. |

### Local only (ignored by git)

| Folder | What it holds | Why it is not committed |
|---|---|---|
| `datasets/` | Links to the BKAI, Fundus-DoFE and SCGM data | Large, and the SCGM license forbids redistribution |
| `checkpoints/` | Link to `medsam_vit_b.pth` | Large model weights |
| `third_party/` | Link to the MedSAM code | Someone else's repository |
| `outputs/` | Raw run folders, including tuning runs | Bulky. The useful parts are copied to `results/<ID>/`. |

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

## Branches and experiment folders

Each experiment has its own branch, named `E<number>(<main detail>)`. Each branch is checked out in its
own folder (a git worktree) under `/home/uday/VPTTA/WaveletMambaTTA_branches/<ID>`, so its uncommitted
changes stay separate. Each folder is linked to this repository: a commit made there goes onto that
branch here. Remove a folder after committing with `git worktree remove <folder>`. The branch stays.

A branch differs from `master` only in:
- the shared tooling (identical in every branch): the fixed `.gitignore`, `run.py`, `summarize.py`, `engine.py`, `metrics.py`, and `wmtta/datasets/`;
- its own `configs/arms/<ID>.yaml` (tuned learning rate or λ_R, from E5 on);
- its own `results/<ID>/`.

| Branch | Stage | Experiment |
|---|---|---|
| `E0(Frozen-MedSAM)` | 0 / I | No adaptation |
| `E1(CEB-MedSAM-spatial-KL-DCR)` | I | Conference method, reproduction check |
| `E1w(Control-wavelet-variable)` | I | E1 objective, Haar coefficients as variables |
| `E2(Wavelet-KL-spatial-DCR)` | I | KL term inside the subbands |
| `E3(Spatial-KL-wavelet-DCR)` | I | DCR term inside the subbands |
| `E4(Wavelet-KL-and-DCR)` | I, II | Both terms inside the subbands |
| `E5(Linear-residual-adapter)` | II | Module: linear |
| `E6(CNN-residual-adapter)` | II | Module: 3 × 3 convolution |
| `E7(Low-rank-residual-adapter)` | II | Module: low-rank |
| `E8(Unidirectional-Mamba)` | II | Module: Mamba, 1 scan |
| `E9(Multidirectional-Mamba)` | II | Module: Mamba, 4 scans |
| `E10(LL-only-refinement)` … `E13(HH-only-refinement)` | III | Correction to one subband only |
| `E14(All-subbands)` | III | Same as E9 (results copied) |
| `E15(Reliability-weighted-KL)` | III | Reliability weights on the KL term |
| `E16(Reliability-weighted-DCR)` | III | Reliability weights on the DCR term |
| `E17(Reliable-segmentation-loss)` | III | L_RSEG in place of L_EM |
| `E18(Complete-framework)` | III | All reliability components |

Order: BKAI first, then Fundus and SCGM. What each experiment does, and why: `experiments.md`.

## Sources

| Paper | What we use |
|---|---|
| CEB-MedSAM (our conference paper, `../LatentCompression`) | vMF modeling, CEB, DCR, entropy term, adaptive stopping, E1 |
| Chen et al., DAL-CRF (ICCV 2025) | Direct latent refinement, prompt protocol, entropy term |
| Fischer, The Conditional Entropy Bottleneck (Entropy 2020) | CEB |
| Lee et al., Compressive Visual Representations (NeurIPS 2021) | vMF encoders, κ values |
| Gu and Dao, Mamba (arXiv 2312.00752) | Selective state-space block |
| Liu et al., VMamba (NeurIPS 2024) | Four-direction 2-D scan |
