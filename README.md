# Spacetime Topological Emergent Micro-Solitons (STEMS) — Numerical Solver & Verification Suite

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24283439.svg)](https://doi.org/10.5281/zenodo.24283439)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Official computational reproduction suite, canonical Robin-regularized Lobatto IIIA boundary value solver, and radial soliton diagnostic codebase for the preprint:

> **Spacetime Topological Emergent Micro-Solitons (STEMS): Effective Field Theory Architecture, Derrick-Bypass via Quartic Axial Torsion, and Off-Shell Charge Quantization**  
> Author: Dev S. Patel (December 2026)  
> DOI: [10.5281/zenodo.24283439](https://doi.org/10.5281/zenodo.24283439)

---

## 🔭 Overview & Key Physical Results

This repository contains the numerical verification script and multi-panel diagnostic figures establishing the existence, core regularity, mechanical stability, and topological charge quantization of **Spacetime Topological Emergent Micro-Solitons (STEMS)**—a classical non-linear Effective Field Theory (EFT) describing localized, singularity-free particle-like topological excitations via an internal $SU(2)$ chiral-frame order parameter $U(x)$ minimally coupled to covariant teleparallel gravity:

* **Sub-Planckian EFT Decoupling & Quartic Axial Torsion Action:** Decouples the Planck-scale gravitational sector (governed by the covariant Teleparallel Equivalent of General Relativity, TEGR) from the internal chiral-frame EFT sector governed by an infrared stiffness scale $f_{\mathrm{frame}} \ll E_P$ ($R_{\mathrm{sol}} = \hbar c / (e_S f_{\mathrm{frame}}) \gg l_{\mathrm{cell}}$). Stabilizes 3D spherical topological solitons against radial collapse via a quartic antisymmetric axial-commutator invariant $\mathcal{T}_{\mathrm{axial}}$ while preventing supercritical horizon formation ($\mathcal{C} \sim 10^{-46}\text{--}10^{-42} \ll 1$).
* **Derrick-Bypass, Anisotropic Stability & Integer Charge Quantization:** Establishes exact teleparallel virial equilibrium ($I_2 = I_4 \equiv E_0 > 0$), proves positive-definite stability against quadrupole shear and squashing deformations ($\mathrm{Tr}(H) = \frac{118}{15}E_0 > 0$, $\det(H) = \frac{304}{45}E_0^2 > 0$), and classifies chiral-frame maps on $\mathbb{R}^3 \cup \{\infty\} \cong S^3$ via $\pi_3(SU(2)) \cong \mathbb{Z}$, yielding an identically conserved off-shell topological current ($\partial_\mu J^\mu \equiv 0$), a Faddeev–Bogomolny bound ($E_{\mathrm{ground}} \approx 1.2314\,E_{\mathrm{FB}}$), and integer electric charge quantization ($q = Q \cdot e_0$).
* **Frobenius Core Regularity & Von Laue Mechanical Equilibrium:** Parity-regular Frobenius expansion $F(r) = 2\pi - c_1 r + c_3 r^3 + \mathcal{O}(r^5)$ cancels $\mathcal{O}(1/r)$ centrifugal poles identically, yielding finite central energy density $\rho_E(0) = \frac{f_{\mathrm{frame}}^2}{\hbar c}\left(3c_1^2 + \frac{5}{16}\alpha_4 c_1^4\right) \approx 973.08\,\frac{f_{\mathrm{frame}}^2}{\hbar c}$, finite dimensionless soliton mass $\tilde{M}_0 \approx 23.2122$, and exact Von Laue radial pressure equilibrium $\int_0^\infty r^2 p_r(r)\,dr = 0$.
* **Ostrogradsky Ghost-Freedom & Caustic-Free Cauchy Hyperbolicity:** Maintains strictly second-order time accelerations while the effective chiral acoustic metric remains strictly hyperbolic and subluminal across the soliton core ($c_{s,\perp}(0)/c \approx 0.7451 < 1$), alongside exact post-Newtonian agreement ($\gamma_{\mathrm{PPN}} = \beta_{\mathrm{PPN}} = 1$).

---

## ⚙️ Solver Architecture & Numerical Diagnostics

* **Function:** Numerically solves the non-linear radial Euler–Lagrange boundary value problem for the ground-state STEMS hedgehog soliton ($\alpha_4 = 1.0$) over $r \in [10^{-2}, 100.0]$ using 4th-order Lobatto IIIA collocation (`scipy.integrate.solve_bvp`, `tol=1e-8`, `max_nodes=100000`) subject to canonical inner ($F(\epsilon) = 2\pi - c_1 \epsilon$, $F'(\epsilon) = -c_1$) and outer ($r_{\max} F'(r_{\max}) + 2 F(r_{\max}) = 0$) Robin boundary conditions.
* **Verification:** Converges across adaptive collocation meshes ($N = 500$ to $8000$) and inner cutoffs ($\epsilon = 10^{-1}$ to $10^{-4}$) to relaxed core slope $c_1 = 8.0301$, central normalized energy density $\tilde{\rho}_E(0) \approx 973.08$, dimensionless mass integral $\tilde{M}_0 \approx 23.2122$, exact teleparallel virial equilibrium $I_2 / I_4 = 1.000000$, integer topological winding degree $Q = 1.000000$, and half-charge radius $r_{1/2} \approx 0.415\sqrt{\alpha_4}$.
* **Outputs:**
  * `STEMS_Soliton_Diagnostics.png` (High-resolution 300 DPI 4-panel diagnostic figure: radial chiral profile $F(r)$, core energy density $\tilde{\rho}_E(r)$, cumulative topological charge $Q(r)$, and Von Laue radial pressure equilibrium $r^2 p_r(r)$).

---

## 📦 Requirements

* Python ≥ 3.8
* `numpy >= 1.24.0`
* `scipy >= 1.10.0`
* `matplotlib >= 3.7.0`

Install all dependencies via `pip`:

```bash
pip install numpy scipy matplotlib
```

---

## 📜 Citation

If you use or verify this computational solver in your research, please cite the STEMS manuscript:

```bibtex
@article{patel2026stems,
  title   = {Spacetime Topological Emergent Micro-Solitons (STEMS): Effective Field Theory Architecture, Derrick-Bypass via Quartic Axial Torsion, and Off-Shell Charge Quantization},
  author  = {Patel, Dev S.},
  year    = {2026},
  month   = {dec},
  doi     = {10.5281/zenodo.24283439},
  url     = {[https://doi.org/10.5281/zenodo.24283439](https://doi.org/10.5281/zenodo.24283439)}
}
```

---

## 📄 License

This project is open-source and distributed under the [MIT License](LICENSE).
