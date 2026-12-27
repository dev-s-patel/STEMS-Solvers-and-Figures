# Chiral-Frame Skyrme–Maxwell Solitons: Stability, Coupled Dirac Spectral Flow, and Electromagnetic Form Factors — Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/static/v1?label=Zenodo%20Concept%20DOI&message=10.5281/zenodo.23375614&color=blue)](https://doi.org/10.5281/zenodo.23375614)
[![Zenodo Software](https://img.shields.io/static/v1?label=Zenodo%20Software&message=10.5281/zenodo.25253097&color=007ec6)](https://doi.org/10.5281/zenodo.25253097)
[![ORCID](https://img.shields.io/static/v1?label=ORCID&message=0009-0003-1557-244X&color=a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/static/v1?label=Python&message=3.8%2B&color=3776ab)](https://www.python.org/)

Fourth-order Lobatto IIIA boundary-value collocation solvers, Sturm–Liouville radial breathing eigensolvers, coupled Skyrme–Dirac boundary-value integrators, relativistic Levinson spectral-flow verifiers, chiral one-loop core polarization (`SymPy`) proofs, and publication figure pipelines accompanying:

> Dev S. Patel, *Chiral-Frame Skyrme–Maxwell Solitons: Stability, Coupled Dirac Spectral Flow, and Electromagnetic Form Factors*, Zenodo Preprint (2026). DOI: `10.5281/zenodo.23375614`.

---

## 1. Theoretical & Computational Overview

This repository verifies the classical stability, coupled constituent Dirac spectral flow, singularity-free U(1)<sub>em</sub> electrodynamics, box-independent elastic electromagnetic form factors, and infrared EFT matching of Q = 1 heavy composite topological solitons in an internal SU(2) chiral-frame Skyrme–Maxwell EFT minimally coupled to covariant TEGR/GR below f<sub>frame</sub> ≪ E<sub>P</sub>:

* **Generalized Virial Stability, Anisotropic Hessian & Hyperbolicity:** Stabilizes 3D Q = 1 solitons via I<sub>4</sub> = I<sub>2</sub> + 3I<sub>0</sub> (I<sub>2</sub> = I<sub>4</sub> ≡ E<sub>0</sub> in the chiral limit) with strictly positive-definite 2 × 2 anisotropic shear Hessian (Tr(ℋ) = (14/3) E<sub>0</sub> > 0, det(ℋ) = (32/9) E<sub>0</sub><sup>2</sup> > 0), Frobenius core regularity (ρ̃<sub>E</sub>(0) = 973.0769 at c<sub>1</sub> = 8.0301), and caustic-free subluminal Cauchy hyperbolicity (c<sub>s,⊥</sub>(0)/c ≈ 0.7451).
* **Coupled Constituent Dirac Co-Localization & Breathing Spectrum:** Solves the quenched and unquenched Kahana–Ripka Skyrme–Dirac system (M̃ = 1.2, α<sub>br</sub> ∈ [0, 2.364]) confirming 96.87%–98.97% Bhattacharyya core co-localization and 𝒱<sub>gen</sub> ≈ 1, while Sturm–Liouville diagonalization proves σ(ℒ<sub>SL</sub>) = [0, ∞) (𝒬(0) ≈ 18.12 > 0) and bounds the minimal SU(2) sector to a single generation (1 : 2.8538 : 4.4225).
* **Callan–Witten U(1)<sub>em</sub> Electrostatics & Box-Independent Form Factors:** Verifies relativistic Levinson spectral-flow conservation (L = L<sub>val</sub> + L<sub>sea</sub> = 1, q<sub>ν</sub> = 0, q<sub>ℓ</sub> = −e<sub>0</sub>), proves r → 0 Coulomb singularity removal (E<sub>r</sub>(0) = 0, Φ̃(0) = 1.41663, I<sub>U</sub> = 0.48416), and evaluates strictly finite, box-independent charge radii and elastic electromagnetic form factors G<sub>E</sub><sup>IS</sup>(q), G<sub>E</sub><sup>IV</sup>(q), G<sub>E</sub><sup>(ℓ)</sup>(q), and G<sub>E</sub><sup>(ν)</sup>(q) for m̃<sub>π</sub> > 0.
* **Chiral One-Loop Core Polarization & Dual Structural No-Go Results:** Establishes both the rigid-cranked hedgehog magnetic-moment no-go and the chiral-limit mass-hierarchy no-go (M<sub>sol</sub> ∈ [1.61, 8.20] TeV), matching virtual core excitations onto light Standard Model leptons via exact chiral Leveille one-loop integrals (κ<sub>M,A</sub><sup>core</sup> = +0.01795, κ<sub>M,B</sub><sup>core</sup> = −0.01930 per doublet) bracketing Λ<sub>core</sub> ∈ [0.656, 3.34] TeV.

---

## 2. Repository Directory Structure

```text
STEMS-Solvers-and-Figures/
├── 01_Soliton_Stability_and_BVP/
│   ├── run_stems_soliton_solver.py
│   └── STEMS_Soliton_Diagnostics.png
├── 02_Spin_Quantization_and_Spectra/
│   ├── run_stems_spectral_solver.py
│   ├── soliton_spinor_overlap.py
│   ├── STEMS_Spectral_Diagnostics.png
│   └── STEMS_Spinor_Overlap.png
├── 03_Skyrme_Maxwell_Electrodynamics/
│   ├── run_gauged_skyrme_maxwell_chiral_soliton.py
│   └── Gauged_Skyrme_Maxwell.png
└── README.md
```

---

## 3. Key Quantitative Verification Benchmarks

* **Ground-State Hedgehog BVP (`01_Soliton_Stability_and_BVP`, α<sub>4</sub> = 1):**
  * Inner/outer Robin collocation convergence (ε = 10<sup>−4</sup>, N = 2000): c<sub>1</sub> = 8.0301, ρ̃<sub>E</sub>(0) = 973.0769, I<sub>2</sub>/I<sub>4</sub> = 1.00000, Q = 1.00000, C<sub>∞</sub> ≈ 1.0798 α<sub>4</sub>
  * Anisotropic Hessian & hyperbolicity: Tr(ℋ) = (14/3) E<sub>0</sub>, det(ℋ) = (32/9) E<sub>0</sub><sup>2</sup>, c<sub>s,⊥</sub>(0)/c ≈ 0.7451
* **Coupled Skyrme–Dirac Overlap & Breathing Spectrum (`02_Spin_Quantization_and_Spectra`):**
  * Quenched (α<sub>br</sub> = 0, M̃ = 1.2): Ẽ/M̃ = +0.26317, 𝒱<sub>gen</sub> = 0.99876, 𝒪<sub>core</sub> = **98.97%**
  * Unquenched (e<sub>S</sub> = 5.45, α<sub>br</sub> = 2.364, M̃ = 1.2): Ẽ/M̃ = −0.02013, 𝒱<sub>gen</sub> = 0.99672, 𝒪<sub>core</sub> = **96.87%**
  * Sturm–Liouville breathing operator: 𝒬(0) ≈ 18.12 > 0, λ̃<sub>1</sub>(12.0) = 0.1322, λ̃<sub>1</sub>(18.0) = 0.0611, λ̃<sub>1</sub>(24.0) = 0.0348 (zero tachyonic modes)
  * 1D spherical Bessel cavity ratios: 1 : 2.8538 : 4.4225 (vs. observed charged leptons 1 : 206.7683 : 3477.150)
* **Electrostatics, Massive Form Factors & Chiral Core Polarization (`03_Skyrme_Maxwell_Electrodynamics`):**
  * Chiral-limit electrostatic baseline: E<sub>r</sub>(0) = 0, Φ̃(0) = 1.41663, I<sub>U</sub> = 0.48416, U<sub>EM</sub>/M<sub>sol</sub> = 0.144% at e<sub>S</sub> = 5.45
  * Massive box-independent benchmark (m̃<sub>π</sub> = 0.2, ξ<sub>max</sub> ∈ [25, 35], I<sub>4</sub>/(I<sub>2</sub> + 3I<sub>0</sub>) = 0.999999): Ẽ<sub>tot</sub> = 5.87629, I<sub>L</sub> = 5.0728, ⟨ξ<sup>2</sup>⟩<sub>IS</sub> = 1.0351, ⟨ξ<sup>2</sup>⟩<sub>IV</sub> = 4.8591, c<sub>R</sub><sup>(ℓ)</sup>/e<sub>0</sub> = −0.4912, c<sub>R</sub><sup>(ν)</sup>/e<sub>0</sub> = +0.3187
  * Massive box-independent benchmark (m̃<sub>π</sub> = 0.5): Ẽ<sub>tot</sub> = 6.13591, I<sub>L</sub> = 3.8322, ⟨ξ<sup>2</sup>⟩<sub>IS</sub> = 0.8355, ⟨ξ<sup>2</sup>⟩<sub>IV</sub> = 2.0009, c<sub>R</sub><sup>(ℓ)</sup>/e<sub>0</sub> = −0.2364, c<sub>R</sub><sup>(ν)</sup>/e<sub>0</sub> = +0.0971
  * Elastic form factor G<sub>E</sub><sup>(ℓ)</sup>(q/Λ<sub>core</sub>) (m̃<sub>π</sub> = 0.2): 1.0000 (0) → 0.9056 (0.5) → 0.7325 (1.0) → 0.3862 (2.0) → 0.1529 (3.0) → 0.0076 (5.0); neutral double-layer G<sub>E</sub><sup>(ν)</sup> peaks at −0.1409 near q = 2Λ<sub>core</sub>
  * Chiral Leveille one-loop core polarization (M̃ = 1.2, e<sub>S</sub> = 5.45): κ<sub>M,A</sub><sup>core</sup> = +0.01795, κ<sub>M,B</sub><sup>core</sup> = −0.01930 ⇒ Λ<sub>core</sub> ≥ 447.6–464.2 GeV (N<sub>c</sub> = 1), Λ<sub>core</sub> ≥ 633.0–656.4 GeV (N<sub>c</sub> = 2), bracketing Λ<sub>core</sub> ∈ [0.656, 3.34] TeV

---

## 4. Quick Reproduction Commands

Requires Python 3.8+ with `numpy`, `scipy`, `sympy`, and `matplotlib`. Execute directly from the repository root:

```bash
python3 01_Soliton_Stability_and_BVP/run_stems_soliton_solver.py
python3 02_Spin_Quantization_and_Spectra/soliton_spinor_overlap.py
python3 02_Spin_Quantization_and_Spectra/run_stems_spectral_solver.py
python3 03_Skyrme_Maxwell_Electrodynamics/run_gauged_skyrme_maxwell_chiral_soliton.py
```

---

## 5. Citation

```bibtex
@misc{patel2026stems,
  author    = {Patel, Dev S.},
  title     = {{Chiral-Frame Skyrme--Maxwell Solitons: Stability, Coupled Dirac Spectral Flow, and Electromagnetic Form Factors}},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23375614},
  url       = {[https://doi.org/10.5281/zenodo.23375614](https://doi.org/10.5281/zenodo.23375614)}
}
```
