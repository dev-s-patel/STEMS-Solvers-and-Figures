# Chiral-Frame Skyrme–Maxwell Solitons: Stability, Coupled Dirac Spectral Flow, and Electromagnetic Form Factors — Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.23375614-blue)](https://doi.org/10.5281/zenodo.23375614)
[![Zenodo Software](https://img.shields.io/badge/Zenodo%20Software-10.5281%2Fzenodo.25253097-007ec6)](https://doi.org/10.5281/zenodo.25253097)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Fourth-order Lobatto IIIA boundary-value collocation solvers, Sturm–Liouville radial breathing eigensolvers, coupled Skyrme–Dirac boundary-value integrators, relativistic Levinson spectral-flow verifiers, chiral one-loop core polarization (`SymPy`) proofs, and publication figure pipelines accompanying:

> Dev S. Patel, *Chiral-Frame Skyrme–Maxwell Solitons: Stability, Coupled Dirac Spectral Flow, and Electromagnetic Form Factors*, Zenodo Preprint (2026). DOI: `10.5281/zenodo.23375614`.

---

## 1. Theoretical & Computational Overview

This repository verifies the classical stability, coupled constituent Dirac spectral flow, singularity-free $U(1)_{\mathrm{em}}$ electrodynamics, box-independent elastic electromagnetic form factors, and infrared EFT matching of $Q = 1$ heavy composite topological solitons in an internal $SU(2)$ chiral-frame Skyrme–Maxwell EFT minimally coupled to covariant TEGR/GR below $f_{\mathrm{frame}} \ll E_P$:

* **Generalized Virial Stability, Anisotropic Hessian & Hyperbolicity:** Stabilizes 3D $Q = 1$ solitons via $I_4 = I_2 + 3I_0$ ($I_2 = I_4 \equiv E_0$ in the chiral limit) with strictly positive-definite $2 \times 2$ anisotropic shear Hessian ($\mathrm{Tr}(\mathcal{H}) = \frac{14}{3}E_0 > 0$, $\det(\mathcal{H}) = \frac{32}{9}E_0^2 > 0$), Frobenius core regularity ($\tilde{\rho}_E(0) = 973.0769$ at $c_1 = 8.0301$), and caustic-free subluminal Cauchy hyperbolicity ($c_{s,\perp}(0)/c \approx 0.7451$).
* **Coupled Constituent Dirac Co-Localization & Breathing Spectrum:** Solves the quenched and unquenched Kahana–Ripka Skyrme–Dirac system ($\tilde{M} = 1.2$, $\alpha_{\mathrm{br}} \in [0, 2.364]$) confirming $96.87\%\text{--}98.97\%$ Bhattacharyya core co-localization and $\mathcal{V}_{\mathrm{gen}} \approx 1$, while Sturm–Liouville diagonalization proves $\sigma(\mathcal{L}_{\mathrm{SL}}) = [0, \infty)$ ($\mathcal{Q}(0) \approx 18.12 > 0$) and bounds the minimal $SU(2)$ sector to a single generation ($1 : 2.8538 : 4.4225$).
* **Callan–Witten $U(1)_{\mathrm{em}}$ Electrostatics & Box-Independent Form Factors:** Verifies relativistic Levinson spectral-flow conservation ($L = L_{\mathrm{val}} + L_{\mathrm{sea}} = 1$, $q_\nu = 0$, $q_\ell = -e_0$), proves $r \to 0$ Coulomb singularity removal ($E_r(0) = 0$, $\tilde{\Phi}(0) = 1.41663$, $I_U = 0.48416$), and evaluates strictly finite, box-independent charge radii and elastic electromagnetic form factors $G_E^{\mathrm{IS}}(q)$, $G_E^{\mathrm{IV}}(q)$, $G_E^{(\ell)}(q)$, and $G_E^{(\nu)}(q)$ for $\tilde{m}_\pi > 0$.
* **Chiral One-Loop Core Polarization & Dual Structural No-Go Results:** Establishes both the rigid-cranked hedgehog magnetic-moment no-go and the chiral-limit mass-hierarchy no-go ($M_{\mathrm{sol}} \in [1.61, 8.20]\,\mathrm{TeV}$), matching virtual core excitations onto light Standard Model leptons via exact chiral Leveille one-loop integrals ($\kappa_{M,A}^{\mathrm{core}} = +0.01795$, $\kappa_{M,B}^{\mathrm{core}} = -0.01930$ per doublet) bracketing $\Lambda_{\mathrm{core}} \in [0.656, 3.34]\,\mathrm{TeV}$.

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

* **Ground-State Hedgehog BVP (`01_Soliton_Stability_and_BVP`, $\alpha_4 = 1$):**
  * Inner/outer Robin collocation convergence ($\epsilon = 10^{-4}$, $N = 2000$): $c_1 = 8.0301$, $\tilde{\rho}_E(0) = 973.0769$, $I_2/I_4 = 1.00000$, $Q = 1.00000$, $C_\infty \approx 1.0798\,\alpha_4$
  * Anisotropic Hessian & hyperbolicity: $\mathrm{Tr}(\mathcal{H}) = \frac{14}{3}E_0$, $\det(\mathcal{H}) = \frac{32}{9}E_0^2$, $c_{s,\perp}(0)/c \approx 0.7451$
* **Coupled Skyrme–Dirac Overlap & Breathing Spectrum (`02_Spin_Quantization_and_Spectra`):**
  * Quenched ($\alpha_{\mathrm{br}} = 0$, $\tilde{M} = 1.2$): $\tilde{E}/\tilde{M} = +0.26317$, $\mathcal{V}_{\mathrm{gen}} = 0.99876$, $\mathcal{O}_{\mathrm{core}} = \mathbf{98.97\%}$
  * Unquenched ($e_S = 5.45$, $\alpha_{\mathrm{br}} = 2.364$, $\tilde{M} = 1.2$): $\tilde{E}/\tilde{M} = -0.02013$, $\mathcal{V}_{\mathrm{gen}} = 0.99672$, $\mathcal{O}_{\mathrm{core}} = \mathbf{96.87\%}$
  * Sturm–Liouville breathing operator: $\mathcal{Q}(0) \approx 18.12 > 0$, $\tilde{\lambda}_1(12.0) = 0.1322$, $\tilde{\lambda}_1(18.0) = 0.0611$, $\tilde{\lambda}_1(24.0) = 0.0348$ (zero tachyonic modes)
  * 1D spherical Bessel cavity ratios: $1 : 2.8538 : 4.4225$ (vs. observed charged leptons $1 : 206.7683 : 3477.150$)
* **Electrostatics, Massive Form Factors & Chiral Core Polarization (`03_Skyrme_Maxwell_Electrodynamics`):**
  * Chiral-limit electrostatic baseline: $E_r(0) = 0$, $\tilde{\Phi}(0) = 1.41663$, $I_U = 0.48416$, $U_{\mathrm{EM}}/M_{\mathrm{sol}} = 0.144\%$ at $e_S = 5.45$
  * Massive box-independent benchmark ($\tilde{m}_\pi = 0.2$, $\xi_{\max} \in [25, 35]$, $I_4/(I_2 + 3I_0) = 0.999999$): $\tilde{E}_{\mathrm{tot}} = 5.87629$, $I_L = 5.0728$, $\langle\xi^2\rangle_{\mathrm{IS}} = 1.0351$, $\langle\xi^2\rangle_{\mathrm{IV}} = 4.8591$, $c_R^{(\ell)}/e_0 = -0.4912$, $c_R^{(\nu)}/e_0 = +0.3187$
  * Massive box-independent benchmark ($\tilde{m}_\pi = 0.5$): $\tilde{E}_{\mathrm{tot}} = 6.13591$, $I_L = 3.8322$, $\langle\xi^2\rangle_{\mathrm{IS}} = 0.8355$, $\langle\xi^2\rangle_{\mathrm{IV}} = 2.0009$, $c_R^{(\ell)}/e_0 = -0.2364$, $c_R^{(\nu)}/e_0 = +0.0971$
  * Elastic form factor $G_E^{(\ell)}(q/\Lambda_{\mathrm{core}})$ ($\tilde{m}_\pi = 0.2$): $1.0000$ ($0$) $\to 0.9056$ ($0.5$) $\to 0.7325$ ($1.0$) $\to 0.3862$ ($2.0$) $\to 0.1529$ ($3.0$) $\to 0.0076$ ($5.0$); neutral double-layer $G_E^{(\nu)}$ peaks at $-0.1409$ near $q = 2\Lambda_{\mathrm{core}}$
  * Chiral Leveille one-loop core polarization ($\tilde{M} = 1.2$, $e_S = 5.45$): $\kappa_{M,A}^{\mathrm{core}} = +0.01795$, $\kappa_{M,B}^{\mathrm{core}} = -0.01930$ $\implies \Lambda_{\mathrm{core}} \ge 447.6\text{--}464.2\,\mathrm{GeV}$ ($N_c = 1$), $\Lambda_{\mathrm{core}} \ge 633.0\text{--}656.4\,\mathrm{GeV}$ ($N_c = 2$), bracketing $\Lambda_{\mathrm{core}} \in [0.656, 3.34]\,\mathrm{TeV}$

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