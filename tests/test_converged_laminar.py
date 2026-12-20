"""Verification test for the upgraded upwind + sparse-LU laminar NACA 0012 projection solver."""

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from airfoil_cfd.converged_laminar import build_airfoil_mask, solve_laminar_naca0012


def test_airfoil_mask_symmetry_at_zero_aoa() -> None:
    x = np.linspace(-0.5, 1.5, 101)
    y = np.linspace(-0.5, 0.5, 51)
    m = build_airfoil_mask(x, y, chord=1.0, alpha_deg=0.0)
    assert np.any(m)
    assert np.array_equal(m, m[:, ::-1])


def test_upwind_sparse_lu_converges_cleanly_re100() -> None:
    sol = solve_laminar_naca0012(reynolds=100.0, alpha_deg=4.0, nx=61, ny=31, n_steps=160)
    assert np.all(np.isfinite(sol["u"]))
    assert np.all(np.isfinite(sol["v"]))
    assert np.all(np.isfinite(sol["p"]))
    assert np.allclose(sol["u"][sol["is_solid"]], 0.0)
    assert np.allclose(sol["v"][sol["is_solid"]], 0.0)
    assert sol["du_hist"][-1] < 0.25 * sol["du_hist"][0]
