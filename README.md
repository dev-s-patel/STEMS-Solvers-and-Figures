# Spacetime Topological Emergent Micro-Solitons: Verification Suite (v2.0)

Numerical collocation solvers, Sturm-Liouville spectral eigensolvers, coupled Skyrme-Dirac boundary-value integrators, relativistic Levinson phase-shift checks, and figure-generation pipelines accompanying:

<<<<<<< HEAD
> **Dev S. Patel**, *Spacetime Topological Emergent Micro-Solitons: Chiral-Frame Stability, Spin-1/2 Quantization, and Gauged Skyrme-Maxwell Electrodynamics*, Zenodo Preprint (2026), [`doi: 10.5281/zenodo.23375614`](https://doi.org/10.5281/zenodo.23375614).
=======
> **Dev S. Patel**, *Spacetime Topological Emergent Micro-Solitons: Chiral-Frame Stability, Spin-1/2 Quantization, and Gauged Skyrme-Maxwell Electrodynamics*, Zenodo Preprint (2026), [`doi: 10.5281/zenodo.24283439`](https://doi.org/10.5281/zenodo.24283439).
>>>>>>> 014ced18e82d5a65bd298c36aa1865b85c2369a8

## Repository Structure

```text
STEMS-Solvers-and-Figures/
├── 01_Soliton_Stability_and_BVP/
│   ├── run_stems_soliton_solver.py
│   └── STEMS_Soliton_Diagnostics.png
├── 02_Spin_Quantization_and_Spectra/
│   ├── run_twist_spectral_solver.py
│   ├── soliton_spinor_overlap.py
│   ├── TWIST_Spectral_Diagnostics.png
│   └── TWIST_Spinor_Overlap.png
└── 03_Skyrme_Maxwell_Electrodynamics/
    ├── run_gauged_skyrme_maxwell_chiral_soliton.py
    └── Gauged_Skyrme_Maxwell.png
```

## Quick Reproduction

Requires Python 3 with `numpy`, `scipy`, and `matplotlib`:

```bash
python3 01_Soliton_Stability_and_BVP/run_stems_soliton_solver.py
python3 02_Spin_Quantization_and_Spectra/soliton_spinor_overlap.py
python3 02_Spin_Quantization_and_Spectra/run_twist_spectral_solver.py
python3 03_Skyrme_Maxwell_Electrodynamics/run_gauged_skyrme_maxwell_chiral_soliton.py
```
