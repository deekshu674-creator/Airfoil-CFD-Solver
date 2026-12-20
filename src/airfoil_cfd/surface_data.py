"""
AAT1-SPECIFIC module for extracting aerodynamic surface data from the CFD solution.

This module extracts pressure data at the airfoil surface and computes
pressure coefficients (Cp).  This is NOT a Module I-III concept; it is
an AAT1 assignment-specific post-processing requirement.
"""

import numpy as np
from typing import Dict, Tuple, Optional


def _find_nearest_fluid_pressure(
    xs: np.ndarray, ys: np.ndarray,
    p: np.ndarray,
    x_grid: np.ndarray, y_grid: np.ndarray,
    is_fluid: np.ndarray,
) -> np.ndarray:
    """For each surface point (xs[k], ys[k]) find nearest fluid cell and return p.

    Parameters
    ----------
    xs, ys : 1-D arrays of surface coordinates.
    p : (Nx, Ny) pressure field.
    x_grid, y_grid : 1-D grid coordinate arrays.
    is_fluid : (Nx, Ny) boolean mask.

    Returns
    -------
    p_surf : 1-D array of surface pressure values.
    """
    Nx, Ny = p.shape
    p_surf = np.zeros(len(xs))

    for k in range(len(xs)):
        # Nearest grid indices
        i = int(np.argmin(np.abs(x_grid - xs[k])))
        j = int(np.argmin(np.abs(y_grid - ys[k])))

        if is_fluid[i, j]:
            p_surf[k] = p[i, j]
        else:
            # Search expanding neighbourhood for nearest fluid cell
            found = False
            for radius in range(1, max(Nx, Ny)):
                i_lo = max(0, i - radius)
                i_hi = min(Nx, i + radius + 1)
                j_lo = max(0, j - radius)
                j_hi = min(Ny, j + radius + 1)

                sub_fluid = is_fluid[i_lo:i_hi, j_lo:j_hi]
                if np.any(sub_fluid):
                    # Find closest fluid cell in the sub-block
                    fi, fj = np.where(sub_fluid)
                    fi_global = fi + i_lo
                    fj_global = fj + j_lo
                    dist = (x_grid[fi_global] - xs[k])**2 + \
                           (y_grid[fj_global] - ys[k])**2
                    best = np.argmin(dist)
                    p_surf[k] = p[fi_global[best], fj_global[best]]
                    found = True
                    break
            if not found:
                p_surf[k] = p[i, j]  # fallback

    return p_surf


def compute_cp(p_surface: np.ndarray, rho: float, U_inf: float) -> np.ndarray:
    """Compute pressure coefficient.

    Cp = p_gauge / (0.5 * rho * U_inf^2)

    The pressure field is gauge pressure (p_absolute - p_infinity),
    so Cp follows directly.
    """
    q_inf = 0.5 * rho * U_inf**2
    return p_surface / q_inf


def get_surface_cp_data(
    p: np.ndarray,
    grid,
    airfoil,
    rho: float,
    U_inf: float,
    is_fluid: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Complete surface Cp extraction.

    Parameters
    ----------
    p : (Nx, Ny) gauge pressure field.
    grid : Grid object with attributes x, y, Nx, Ny.
    airfoil : AirfoilGeometry with x_upper, y_upper, x_lower, y_lower, chord, le_pos.
    rho : density.
    U_inf : freestream speed.
    is_fluid : optional (Nx, Ny) mask.  If None, computed from geometry.

    Returns
    -------
    dict with keys:
        x_upper, y_upper, cp_upper,
        x_lower, y_lower, cp_lower,
        x_over_c_upper, x_over_c_lower
    """
    if is_fluid is None:
        from geometry import classify_cells
        is_fluid, _, _ = classify_cells(grid.x, grid.y, airfoil)

    # Extract pressure at upper and lower surface points
    p_upper = _find_nearest_fluid_pressure(
        airfoil.x_upper, airfoil.y_upper,
        p, grid.x, grid.y, is_fluid,
    )
    p_lower = _find_nearest_fluid_pressure(
        airfoil.x_lower, airfoil.y_lower,
        p, grid.x, grid.y, is_fluid,
    )

    cp_upper = compute_cp(p_upper, rho, U_inf)
    cp_lower = compute_cp(p_lower, rho, U_inf)

    # Normalized coordinates (x/c)
    x_over_c_upper = (airfoil.x_upper - airfoil.le_pos[0]) / airfoil.chord
    x_over_c_lower = (airfoil.x_lower - airfoil.le_pos[0]) / airfoil.chord

    return {
        'x_upper': airfoil.x_upper,
        'y_upper': airfoil.y_upper,
        'cp_upper': cp_upper,
        'x_lower': airfoil.x_lower,
        'y_lower': airfoil.y_lower,
        'cp_lower': cp_lower,
        'x_over_c_upper': x_over_c_upper,
        'x_over_c_lower': x_over_c_lower,
    }


def interpolate_cp_at_x(
    x_upper: np.ndarray, cp_upper: np.ndarray,
    x_lower: np.ndarray, cp_lower: np.ndarray,
    x_target: float, chord: float,
) -> Tuple[float, float]:
    """Interpolate Cp at a specific x position for both surfaces."""
    from scipy.interpolate import interp1d

    f_up = interp1d(x_upper, cp_upper, kind='linear',
                    bounds_error=False, fill_value='extrapolate')
    f_low = interp1d(x_lower, cp_lower, kind='linear',
                     bounds_error=False, fill_value='extrapolate')
    return float(f_up(x_target)), float(f_low(x_target))
