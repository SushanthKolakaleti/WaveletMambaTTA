# Architecture: equations and code

**Updated:** 2026-12-13 19:31 IST

The equations follow the deck. Each row names the code that implements the equation.

## Inputs and variables

| Equation | Meaning | Code |
|---|---|---|
| Z⁰ = E(x) ∈ ℝ^{C×H×W}, P⁰ = D(Z⁰, E_p(b)) | Frozen embedding and prediction. MedSAM: C = 256, H = W = 64 | `backbones/medsam.py` |
| x′ = clip(g·x^q, 0, 1), g ~ U[0.8, 1.2], q = 1.25^u, u ~ U[−1, 1]; Z′ = E(x′) | Augmented view. Pixels stay in place, so position i of Z⁰ and of Z′ covers the same region. | `adaptation/views.py` |
| Conference: Z* = argmin_Z L(Z; x, b) | The 1,048,576 embedding values are the variables | `adaptation/direct_latent.py` (`SpatialDirect`) |
| Extension: φ* = argmin_φ L(φ; x, b), Z* = Z⁰ + ΔZ_φ | Only the refiner parameters φ are the variables. φ is reset for every image. | `adaptation/mamba_latent.py` |

## Wavelet decomposition

| Equation | Meaning | Code |
|---|---|---|
| LL = (a+b+c+d)/2, LH = (a−b+c−d)/2, HL = (a+b−c−d)/2, HH = (a−b−c+d)/2 | Haar DWT of each 2 × 2 block [[a, b], [c, d]], for every channel. First letter: filter along the rows. Second letter: filter along the columns. | `modules/wavelet.py` |
| U^s = 𝒲(Z⁰)^s, V^s = 𝒲(Z′)^s, each 256 × 32 × 32, M = 1024 | Subbands of the two embeddings. V^s stays fixed. | `engine._wavelet_reference` |
| 𝒲⁻¹(𝒲(Z)) = Z | Orthonormal, exact reconstruction. Measured error on MedSAM: 1.2 × 10⁻⁷. | `tests/test_modules.py`, `check_setup.py` |

## Selective state-space refiner

| Equation | Meaning | Code |
|---|---|---|
| F_i = [U_i^LL; U_i^LH; U_i^HL; U_i^HH] ∈ ℝ^{4C}, Q_i = W_in F_i + b_in ∈ ℝ^d, d = 32 | Joint subband representation | `ResidualSubbandRefiner.in_proj` |
| h_i = Ā_i h_{i−1} + B̄_i Q_i, Y_i = C_i h_i + D Q_i | Selective scan. Ā_i = exp(Δ_i A), and Δ_i, B_i, C_i depend on the input. | `modules/selective_scan.py`, `modules/mamba.py` |
| Y = ¼ Σ_r Restore_r(Mamba_φ(Scan_r(Q))) | Four scan directions, one shared block | `modules/multidirectional_scan.py` |
| R_i^s = W_out^s Y_i + b_out^s, Ũ_i^s = U_i^s + R_i^s | One context, four residual corrections | `ResidualSubbandRefiner.forward` |
| W_out = 0, b_out = 0 ⇒ Ũ = U ⇒ Ẑ_φ = Z⁰ | Zero initialization. Checked: every arm gives the frozen mask before adaptation. | `check_setup.py` step 7 |

Parameters: in-proj 32,800 + Mamba 9,856 + out-proj 33,792 = **76,448**.
The Mamba block is a plain-PyTorch copy of the mamba-ssm layer layout. Its scan is parallel
(Hillis–Steele, log₂ M steps). The `mamba_ssm` CUDA block is optional (`refiner.backend`).

## Probabilistic subband modeling and CEB

| Equation | Meaning | Code |
|---|---|---|
| μ_{e,i}^s = Ũ_i^s/‖Ũ_i^s‖, μ_{b,i}^s = V_i^s/‖V_i^s‖ | Forward vMF moves with φ. Backward vMF is fixed. | `engine.adapt` |
| e_i^s(z) = C_C(κ_e) exp(κ_e μ_{e,i}^{s⊤} z), b_i^s(z) = C_C(κ_b) exp(κ_b μ_{b,i}^{s⊤} z) | κ_e = 1024, κ_b = 10 | `modules/vmf.py` |
| L_WCEB = Σ_s w_s β_s I(X; Z_s ∣ X′) − Σ_s w_s I(X′; Z_s) | Wavelet-domain CEB. It is made tractable by the two terms below. | — |
| L_KL^s = κ_b A_C(κ_e)/M · Σ_i (1 − μ_{e,i}^{s⊤} μ_{b,i}^s), L_WKL = Σ_s w_s L_KL^s | Subband compression. A_C(κ) = I_{C/2}(κ)/I_{C/2−1}(κ). | `losses/wavelet_kl.py` |
| L_DCR^s = −1/M Σ_i log [exp(κ_b z_i^{s⊤} μ_{b,i}^s) / Σ_j exp(κ_b z_i^{s⊤} μ_{b,j}^s)], z_i^s ~ e_i^s | Subband DCR. Positives and negatives come from the same subband only. | `losses/wavelet_contrastive.py` |
| ‖U_i^s‖ or ‖V_i^s‖ < 10⁻³ × subband median ⇒ excluded | Near-zero vectors have no reliable direction | `losses/reliability.py` (`min_norm_ratio`) |
| r_i^s = 2 a_i^s b_i^s / ((a_i^s)² + (b_i^s)² + ε), a = ‖U_i^s‖, b = ‖V_i^s‖ | Reliability. Fixed, no gradient. | `losses/reliability.py` |
| L_RKL^s = Σ_i r_i^s ℓ_KL^{i,s} / (Σ_i r_i^s + ε), and L_RDCR^s in the same form | Reliability-weighted alignment (E15, E16) | `vmf_kl(weights=)`, `dcr(weights=)` |

## Reconstruction and segmentation terms

| Equation | Meaning | Code |
|---|---|---|
| Z̃_φ = 𝒲⁻¹(Ũ^LL, Ũ^LH, Ũ^HL, Ũ^HH) | Back to a spatial embedding | `ModuleRefinement.forward` |
| Ẑ_{φ,i} = ‖Z_i⁰‖ Z̃_{φ,i}/‖Z̃_{φ,i}‖, P_φ = D(Ẑ_φ, E_p(b)) | Magnitude preservation (`magnitude_preservation`, can be ablated) | `engine.adapt` (`decode`) |
| L_EM = −Σ_{p∈𝒞} P_{φ,p} log P_{φ,p}, 𝒞 = {p : P_{φ,p} ≥ α}, α = 0.95 | Foreground entropy, kept from the conference paper | `losses/foreground_entropy.py` |
| P′ = D(Z′, E_p(b)), u_p = ∣P_p⁰ − P′_p∣, r_p = 1 − u_p; 𝒞_F = {min(P⁰, P′) ≥ α}, 𝒞_B = {max(P⁰, P′) ≤ 1 − α} | Cross-view reliable pixels. Fixed. | `losses/reliable_segmentation.py` |
| L_RSEG = −Σ_{𝒞_F} r_p log P_φ / (Σ r_p + ε) − Σ_{𝒞_B} r_p log(1 − P_φ) / (Σ r_p + ε) | Reliable foreground and background | `losses/reliable_segmentation.py` |

## Objectives and stopping

| Equation | Used by |
|---|---|
| L = β L_KL + L_DCR + λ L_EM (spatial) | E1, E1w |
| L = β L_WKL + L_WDCR + λ L_EM, w_s = ¼, β = 1, λ = 10⁻⁴ | E4–E16 (E2 and E3 mix one spatial term and one wavelet term) |
| L = Σ_s w_s [β_s L_RKL^s + L_RDCR^s] + λ_R L_RSEG | E18. λ_R is not set yet; tune it on the BKAI training split. |
| Stop at IoU(M̂^(t), M̂^(t−1)) ≥ 0.99 three times in a row, or at T_max = 100. Adam, lr 2 × 10⁻³. | All arms |

## Analysis (no code)

ΔZ ≈ −η J_φ J_φ^⊤ ∇_Z L, rank(J_φ J_φ^⊤) ≤ dim φ = 76,448. This holds for plain gradient descent
under linearization. It does not hold exactly for Adam.

## Implementation decisions not fixed by the deck

| Decision | Choice | Why |
|---|---|---|
| Variable of E2–E4 ("direct latent") | The embedding Z, as in E1. The subband terms use 𝒲(Z). Decided 2026-12-13 (experiments.md D1). | One component at a time: E1 → E2/E3/E4 changes only the loss |
| Control for the change of variable | E1w: E1 objective, variable U | The deck asks for this control (slides 27, 82). It separates the variable change from the objective change. |
| Linear adapter (E5) | in-proj → Linear(d, d) → zero out-proj, 67,648 parameters | Position-wise, no context. Parameter count near Mamba. |
| CNN adapter (E6) | in-proj → 3×3 conv + GELU → zero out-proj, 75,840 parameters | Local context only. Parameter count near Mamba. |
| Low-rank adapter (E7) | R = A Bᵀ, A ∈ ℝ^{1024×37}, B ∈ ℝ^{1024×37}, B = 0, 75,776 parameters | Input-independent low-rank correction |
| Stage III refiner | E9's refiner | Change it if Stage II selects another refiner |
| Single-subband arms (E10–E13) | Only that subband gets a correction. The losses still use all four subbands. | The deck does not say. Change `loss_subbands` to test the other reading. |
| Displaced prompt dpS | Shift the perfect box by S × box size in one of 8 directions | The deck leaves the levels to the protocol |
| Seeds | Same view and vMF seeds as CEB-MedSAM | All arms pair image by image with E1 |
