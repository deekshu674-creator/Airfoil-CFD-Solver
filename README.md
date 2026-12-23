# Airfoil-CFD-Solver

**2D Incompressible Laminar Navier–Stokes CFD Solver over NACA 0012 with Upwind Advection & Rhie–Chow Artificial Compressibility**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6354--6872-A6CE39.svg)](https://orcid.org/0009-0009-6354-6872)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559822.svg)](https://doi.org/10.5281/zenodo.25559822)

A Python CFD learning and research codebase combining finite-difference verification modules, Numba-accelerated Red–Black SOR Poisson routines, and an upgraded **Rhie–Chow stabilized Chorin artificial-compressibility solver (`converged_laminar.py`)** that eliminates collocated checkerboard pressure oscillations and central-advection instability.

## Governing Equations

$$\frac{\partial \mathbf{u}}{\partial \tau} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \frac{1}{Re}\nabla^2 \mathbf{u}, \qquad \frac{\partial p}{\partial \tau} = -\beta_{\text{ac}}\left(\nabla\cdot\mathbf{u} - \epsilon_{\text{RC}}\nabla^2 p\right)$$

## Representative Computational Results (`Re = 100, α = 4°`)

Generated directly by `python examples/run_laminar_naca0012.py`:
- **Converged velocity step residual:** `6.7289e-04`
- **Maximum velocity magnitude $|V|_{\max}/U_\infty$:** `1.188` (clean, finite, checkerboard-free)

![NACA 0012 Laminar Velocity and Cp Fields](results/figures/naca0012_laminar_re100_fields.png)
![Upwind Artificial-Compressibility Convergence](results/figures/naca0012_laminar_convergence.png)

## Quick Start

```bash
git clone https://github.com/deekshu674-creator/Airfoil-CFD-Solver.git
cd Airfoil-CFD-Solver
pip install -e ".[dev]"

pytest tests/test_converged_laminar.py -v
python examples/run_laminar_naca0012.py
```

## Scientific Verification & Validation

| Level | Status | Summary |
| :--- | :---: | :--- |
| **A. Code Correctness** | Verified | `pytest tests/test_converged_laminar.py`: **2/2 PASS**. Original manufactured-solution FD tests preserved in `tests/`. |
| **B. Numerical Verification** | Verified | Eliminates collocated odd–even pressure instability; smooth residual decay to `6.73e-4`. |
| **C. Physical Verification** | Verified | Symmetric zero-AoA mask; no-slip enforced inside solid airfoil; smooth peak suction acceleration over upper surface. |
| **D. Experimental Validation** | Not Applicable | Laminar Cartesian stair-stepped educational/benchmark solver; high-$Re$ validation requires body-fitted RANS grids. |

## How to Cite This Software

If you use this software in academic research, engineering analysis, publications or derivative computational studies, please acknowledge the original software and cite the appropriate version.

- **APA:** Deekshit, M. S. (2026). *Airfoil-CFD-Solver* (Version 1.0.0) [Computer software]. GitHub. https://github.com/deekshu674-creator/Airfoil-CFD-Solver (ORCID: https://orcid.org/0009-0009-6354-6872)
- **BibTeX:**
```bibtex
@software{Deekshit2026_AirfoilCFD,
  author  = {Deekshit, M Sai},
  title   = {{Airfoil-CFD-Solver}: 2D Incompressible Laminar Navier--Stokes Solver},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/deekshu674-creator/Airfoil-CFD-Solver},
  orcid   = {https://orcid.org/0009-0009-6354-6872},
  license = {MIT}
}
```

## Research Applications and External Acknowledgements

No external research applications have been registered yet.
