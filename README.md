# Non-Perturbative Soliton Barriers, Chimera Baryons, and Colored pNGB Dynamics in the Sp(4) Model M8+ Composite-Higgs Sector — Verification Suite

[![Zenodo Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23375614.svg)](https://doi.org/10.5281/zenodo.23375614)
[![Zenodo Software](https://zenodo.org/badge/DOI/10.5281/zenodo.25253097.svg)](https://doi.org/10.5281/zenodo.25253097)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Fourth-order Lobatto IIIA boundary-value collocation solvers, transverse S<sup>5</sup> Sturm–Liouville eigensolvers, coupled SU(2)<sub>L</sub>-gauged Skyrmion barrier integrators, Callan–Coleman–Wess–Zumino (CCWZ) Coleman–Weinberg Higgs potential root-finders, exact one-loop Leveille dipole verifiers, GMOR colored pNGB/leptoquark spectrum calculators, proton-decay (p → K<sup>+</sup>ν) audits, and publication PDF figure pipelines accompanying:

> Dev S. Patel, *Non-Perturbative Soliton Barriers, Chimera Baryons, and Colored pNGB Dynamics in the Sp(4) Model M8+ Composite-Higgs Sector*, Zenodo Preprint (2026). DOI: `10.5281/zenodo.23375614`.

---

## 1. Theoretical & Computational Overview

This repository verifies the three dynamical pillars of the asymptotically free Sp(4) Model M8+ composite-Higgs sector (4ψ<sub>4</sub> + 6χ<sub>q,5</sub> + 1χ<sub>l,5</sub>, b<sub>0</sub> = 5, b<sub>1</sub> = −21, Λ<sub>conf</sub> = 10 TeV) anchored at f<sub>H</sub> ∈ [1.00, 1.25] TeV (lower LHC edge 850 GeV, e<sub>S</sub> = 5.45, Λ<sub>core</sub> ∈ [5.45, 6.81] TeV) in a single canonical ChPT/Skyrme normalization:

* **Pillar 1 — Electroweak Soliton Barriers & c<sub>+</sub> < 0 EFT Breakdown:** Establishes that the custodial S<sup>3</sup> ⊂ S<sup>5</sup> hedgehog (M<sub>cl</sub> = 13.380 f<sub>H</sub> ∈ [11.373, 16.725] TeV) is a bosonic index-1 unwinding barrier inside SU(4)/Sp(4) ≅ S<sup>5</sup> (π<sub>3</sub>(S<sup>5</sup>) = π<sub>4</sub>(S<sup>5</sup>) = 0, k<sub>WZW</sub> = 4 even) with a single transverse h/η tachyonic eigenmode (λ<sub>⊥,0</sub> = −5.42378, |ω<sub>⊥</sub>| = 12.69 TeV, τ<sub>unwind</sub> ~ 5.19 × 10<sup>−29</sup> s). Proves that the radiative c<sub>+</sub> < 0 drift and integrated-out singlet scalar exchange (Δc<sub>+</sub><sup>(S)</sup> = −2.441 × 10<sup>−4</sup>, consistent with ℓ<sub>1</sub> + ℓ<sub>2</sub> > 0 positivity) breach local Legendre convexity (κ<sub>+</sub><sup>loc</sup> = −0.2331) at k ~ f<sub>H</sub>, mandating dynamical scalar or 𝒪(∂<sup>6</sup>) stabilization, and solves the full SU(2)<sub>L</sub>-gauged barrier (−0.208% screening).
* **Pillar 2 — Chimera Baryons (ψψχ<sub>q</sub>, ψψχ<sub>l</sub>), Finite CCWZ Higgs Lock & Muon g − 2:** Solves the exact 4 × 4 CCWZ top-partner mass matrix in the minimal 5 + 1 embedding, proving zero quadratic divergence, enforcing the M<sub>1</sub> < M<sub>Q</sub> EWSB selection rule, locking m<sub>t</sub>(1 TeV) = 150.08 GeV and m<sub>h</sub> = 125.1 GeV with HL-LHC-accessible top partners (M<sub>X5/3</sub> = M<sub>T1</sub> ∈ {1.375, 1.662, 2.168} TeV), and softening little-hierarchy tuning by 20–27% (Δ<sub>A</sub> = 17.4, 23.8, 36.0). Evaluates exact one-loop Leveille core polarization for ψψχ<sub>l</sub> partners (|Δa<sub>μ</sub>| ∈ [1.73, 4.02] × 10<sup>−11</sup> ≪ 10<sup>−9</sup>) and anchors the partial-compositeness (ε<sub>0</sub> = 0.0212) and ΔL = 2 Majorana (⟨χ<sub>l</sub>χ<sub>l</sub>⟩ ≠ 0) handoff.
* **Pillar 3 — Colored SU(7)/SO(7) pNGBs, φ<sub>LQ</sub> Proton Decay & ℤ<sub>2</sub> Defect:** Computes the 33-pNGB spectrum (5 EW + 27 SU(7)/SO(7) + 1 anomaly-free U(1) singlet a with Q<sub>ψ</sub> : Q<sub>χ</sub> = 7 : −2), derives minimum gauge-invariant bare masses (m<sub>χq</sub> ≥ 112.5 GeV, m<sub>χl</sub> ≥ 547.5 GeV) clearing LHC Run-2 bounds, proves Super-Kamiokande p → K<sup>+</sup>ν protection via exact microscopic U(1)<sub>B</sub> conservation (λ<sub>QQ</sub><sup>ds</sup> = 0; Planck-suppressed τ = 2.58 × 10<sup>39</sup> yr), and verifies prompt strong dissolution of the π<sub>3</sub>(SU(7)/SO(7)) = ℤ<sub>2</sub> defect above Λ<sub>conf</sub> (τ<sub>def</sub> ~ 4.92 × 10<sup>−28</sup> s).

---

## 2. Repository Directory Structure

```text
STEMS-Solvers-and-Figures/
├── 01__Soliton_Barriers_cPlus/
│   ├── run_soliton_barriers_cplus.py
│   └── STEMS_Soliton_Barriers_cPlus.pdf
├── 02__Chimera_CCWZ_Higgs/
│   ├── run_chimera_ccwz_higgs.py
│   └── STEMS_Chimera_CCWZ_Higgs.pdf
├── 03__Colored_pNGB_LQ_Z2/
│   ├── run_colored_pngb_lq_z2.py
│   └── STEMS_Colored_pNGB_LQ_Z2.pdf
└── README.md
```

---

## 3. Key Quantitative Verification Benchmarks

* **Pillar 1 — Soliton Barriers & c<sub>+</sub> Stability (`01__Soliton_Barriers_cPlus`, e<sub>S</sub> = 5.45, g = 0.6529):**
  * Custodial S<sup>3</sup> baseline (canonical Robin BCs): a = 2.00753, Q = 1.000004, I<sub>2</sub> = 2.90124, I<sub>4</sub> = 2.90154, I<sub>2</sub>/I<sub>4</sub> = 0.999897, M<sub>cl</sub>(S<sup>3</sup>) = {11.373, 13.380, 16.725} TeV for f<sub>H</sub> = {0.85, 1.00, 1.25} TeV
  * S<sup>5</sup> transverse Sturm–Liouville mode: 1 tachyonic mode λ<sub>⊥,0</sub> = −5.42378, |ω<sub>⊥</sub>| = 12.69 TeV, τ<sub>unwind</sub> ~ 5.19 × 10<sup>−29</sup> s (stabilization requires m<sub>η</sub> > 24.89 TeV vs. physical 508 GeV)
  * 𝒪(∂<sup>4</sup>) c<sub>+</sub> < 0 breakdown: κ<sub>+</sub><sup>loc</sup> = −0.2331 (at ξ = 1.044); pure-Skyrme RG drift κ<sub>+</sub>(f<sub>H</sub>) = −0.2750, κ<sub>+</sub>(m<sub>W</sub>) = −0.8829; integrated-out singlet scalar (M<sub>S</sub> = 4f<sub>H</sub>, c<sub>S</sub> = 1) gives Δc<sub>+</sub><sup>(S)</sup> = −2.441 × 10<sup>−4</sup> ⇒ κ<sub>+</sub>(0) = −0.8660, κ<sub>+</sub>(f<sub>H</sub>) = −1.2042
  * Coupled SU(2)<sub>L</sub>-gauged barrier (γ<sub>YM</sub> = 69.679): a<sub>max</sub> = 0.00329, −0.208% gauge screening, M<sub>barrier</sub> = {11.349, 13.352, 16.690} TeV
* **Pillar 2 — Chimera Baryons & CCWZ Higgs Potential (`02__Chimera_CCWZ_Higgs`, M<sub>1</sub>/M<sub>Q</sub> = 0.86, y<sub>L</sub> = y<sub>R</sub>):**
  * Top-partner lock (m<sub>t</sub>(1 TeV) = 150.08 GeV, m<sub>h</sub> = 125.1 GeV): y<sub>L</sub> = y<sub>R</sub> = 1.599–1.600, M<sub>X5/3</sub> = M<sub>T1</sub> = {1.375, 1.662, 2.168} TeV, M<sub>T2</sub> = {1.779, 2.125, 2.720} TeV
  * Little-hierarchy tuning softening: Δ<sub>A</sub><sup>CCWZ</sup> = {17.4, 23.8, 36.0} vs. pure sin<sup>2</sup>θ {21.8, 31.0, 49.5} (−20.2% to −27.3%)
  * Leptonic chimera muon g − 2 (4× multiplicity, M̃ = 1.2): Δa<sub>μ</sub><sup>core</sup> ∈ [+1.73, +3.73] × 10<sup>−11</sup> (Case A) and [−4.02, −1.86] × 10<sup>−11</sup> (Case B) ≪ 10<sup>−9</sup>; partial-compositeness handoff ε<sub>L</sub>ε<sub>R</sub> = 4.5068 × 10<sup>−4</sup> (ε<sub>0</sub> = 0.0212), double-seesaw Λ<sub>UV</sub> = 56.5 TeV
* **Pillar 3 — Colored SU(7)/SO(7) pNGBs, φ<sub>LQ</sub> Proton Decay & ℤ<sub>2</sub> Defect (`03__Colored_pNGB_LQ_Z2`, α<sub>s</sub> = 0.085):**
  * Pure QCD-loop floors at f<sub>H</sub> = 1.00 TeV (m<sub>ρχ</sub> = 4 TeV): π<sub>8</sub> = 1.162 TeV, π<sub>6</sub> = 1.225 TeV, φ<sub>LQ</sub> = 0.775 TeV (MAC-boosted 1.59×: 1.848, 1.948, 1.232 TeV)
  * Minimum bare masses clearing Run-2 floors: m<sub>χq</sub> ≥ 112.5 GeV, m<sub>χl</sub> ≥ 547.5 GeV; benchmark (150, 550) GeV ⇒ π<sub>8</sub> = 1.597 TeV, π<sub>6</sub> = 1.643 TeV, φ<sub>LQ</sub> = 1.844 TeV, s<sub>0</sub> = 1.986 TeV
  * Proton decay (p → K<sup>+</sup>ν, Super-K > 5.9 × 10<sup>33</sup> yr): unprotected PC excluded (τ = 7.21 × 10<sup>9</sup>–2.35 × 10<sup>20</sup> yr); microscopic U(1)<sub>B</sub> enforces λ<sub>QQ</sub><sup>ds</sup> = 0, with Planck-suppressed ΔB = 1 giving |λ<sub>eff</sub>| = 1.39 × 10<sup>−28</sup> ⇒ τ = 2.58 × 10<sup>39</sup> yr
  * π<sub>3</sub>(SU(7)/SO(7)) = ℤ<sub>2</sub> defect: M<sub>def</sub> ∈ [13.38, 21.27] TeV at f<sub>H</sub> = 1.00 TeV; prompt strong dissolution above Λ<sub>conf</sub> = 10 TeV gives τ<sub>def</sub> ~ 4.92 × 10<sup>−28</sup> s (zero relic danger)

---

## 4. Quick Reproduction Commands

Requires Python 3.8+ with `numpy`, `scipy`, `sympy`, and `matplotlib`. Execute directly from the repository root:

```bash
python3 01__Soliton_Barriers_cPlus/run_soliton_barriers_cplus.py
python3 02__Chimera_CCWZ_Higgs/run_chimera_ccwz_higgs.py
python3 03__Colored_pNGB_LQ_Z2/run_colored_pngb_lq_z2.py
```

---

## 5. Citation

```bibtex
@misc{patel2026stems,
  author    = {Patel, Dev S.},
  title     = {{Non-Perturbative Soliton Barriers, Chimera Baryons, and Colored pNGB Dynamics in the Sp(4) Model M8+ Composite-Higgs Sector}},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23375614},
  url       = {[https://doi.org/10.5281/zenodo.23375614](https://doi.org/10.5281/zenodo.23375614)}
}
```