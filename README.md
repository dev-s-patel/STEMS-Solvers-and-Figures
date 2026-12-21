# Spacetime Topological Emergent Micro-Solitons: Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.23375614-0f4c81)](https://doi.org/10.5281/zenodo.23375614)
[![Zenodo Software](https://img.shields.io/badge/Zenodo%20Software%20-10.5281%2Fzenodo.25253098-1b7837)](https://doi.org/10.5281/zenodo.25253098)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Numerical collocation solvers, Sturm–Liouville spectral eigensolvers, coupled Skyrme–Dirac boundary-value integrators, relativistic Levinson phase-shift checks, and figure-generation pipelines accompanying:

> **Dev S. Patel**, *Spacetime Topological Emergent Micro-Solitons: Chiral-Frame Stability, Spin-1/2 Quantization, and Gauged Skyrme–Maxwell Electrodynamics*, Zenodo Preprint (2026), [`doi: 10.5281/zenodo.23375614`](https://doi.org/10.5281/zenodo.23375614).

## Repository Structure

```text
STEMS-Solvers-and-Figures/
|-- 01_Soliton_Stability_and_BVP/
|   |-- run_stems_soliton_solver.py
|   |-- STEMS_Soliton_Diagnostics.png
|-- 02_Spin_Quantization_and_Spectra/
|   |-- run_stems_spectral_solver.py
|   |-- soliton_spinor_overlap.py
|   |-- STEMS_Spectral_Diagnostics.png
|   |-- STEMS_Spinor_Overlap.png
|-- 03_Skyrme_Maxwell_Electrodynamics/
|   |-- run_gauged_skyrme_maxwell_chiral_soliton.py
|   |-- Gauged_Skyrme_Maxwell.png
```

---

## Quick Reproduction

Requires Python 3 with `numpy`, `scipy`, and `matplotlib`:

```bash
cd 01_Soliton_Stability_and_BVP && python3 run_stems_soliton_solver.py && cd ..
cd 02_Spin_Quantization_and_Spectra && python3 run_stems_spectral_solver.py && python3 soliton_spinor_overlap.py && cd ..
cd 03_Skyrme_Maxwell_Electrodynamics && python3 run_gauged_skyrme_maxwell_chiral_soliton.py && cd ..
```

## Citation

```bibtex
@misc{patel2026stems,
  author    = {Patel, Dev S.},
  title     = {{Spacetime Topological Emergent Micro-Solitons: Chiral-Frame Stability, Spin-1/2 Quantization, and Gauged Skyrme--Maxwell Electrodynamics}},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23375614},
  url       = {https://doi.org/10.5281/zenodo.23375614}
}
```
