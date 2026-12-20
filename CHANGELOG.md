# Changelog

## [1.0.0] - 2026-12-14

### Added
- Imported original modular `AAT1_NACA0012` finite-difference, geometry, and Numba Red–Black SOR pressure-Poisson modules.
- Added `src/airfoil_cfd/converged_laminar.py`: upwind-advection, Rhie–Chow stabilized Chorin artificial-compressibility solver that eliminates collocated checkerboard instability and converges cleanly at `Re = 100` (`final_du_l2 = 6.73e-4`, `max|V| = 1.188`).
- Added `examples/run_laminar_naca0012.py`, `tests/test_converged_laminar.py`, and citation metadata (`CITATION.cff`, `.zenodo.json`, `AUTHORS.md`).
