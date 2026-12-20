"""
Boundary conditions for 2-D incompressible viscous CFD solver.

Grid convention: arrays are (Nx, Ny), phi[i,j] at (x[i], y[j]).
- i=0   is LEFT   boundary (x = X_MIN = -0.300 m)
- i=Nx-1 is RIGHT  boundary (x = X_MAX = +0.600 m)
- j=0   is BOTTOM boundary (y = Y_MIN = -0.300 m)
- j=Ny-1 is TOP    boundary (y = Y_MAX = +0.300 m)
"""

import numpy as np
from numba import njit


# ==============================================================================
# SECTION 1: Physical Boundary Conditions (Module I)
#
# These boundary conditions are specified by the AAT1 assignment specification.
# Left, top, and bottom outer boundaries: freestream velocity.
# Airfoil surface: no-slip, stationary wall.
# ==============================================================================

def apply_velocity_bc(u: np.ndarray, v: np.ndarray,
                      u_inf: float, v_inf: float,
                      is_solid: np.ndarray) -> None:
    """Apply physical velocity boundary conditions (Module I).

    - LEFT, TOP, BOTTOM: u = u_inf, v = v_inf  (Dirichlet freestream)
    - AIRFOIL: u = 0, v = 0                     (no-slip stationary wall)

    Modifies u, v in-place.
    """
    # LEFT boundary (i = 0)
    u[0, :] = u_inf
    v[0, :] = v_inf

    # BOTTOM boundary (j = 0)
    u[:, 0] = u_inf
    v[:, 0] = v_inf

    # TOP boundary (j = Ny-1)
    u[:, -1] = u_inf
    v[:, -1] = v_inf

    # AIRFOIL SURFACE — no-slip (Module I: physical BC)
    u[is_solid] = 0.0
    v[is_solid] = 0.0


def apply_outlet_bc(u: np.ndarray, v: np.ndarray) -> None:
    """Apply outlet velocity boundary condition at RIGHT boundary.

    IMPLEMENTATION ASSUMPTION — not specified by AAT1. See docs/assumptions.md.
    Zero-gradient Neumann: du/dx = 0, dv/dx = 0 at x = X_MAX.
    """
    # IMPLEMENTATION ASSUMPTION — not specified by AAT1.
    u[-1, :] = u[-2, :]
    v[-1, :] = v[-2, :]


def apply_all_velocity_bc(u: np.ndarray, v: np.ndarray,
                          u_inf: float, v_inf: float,
                          is_solid: np.ndarray) -> None:
    """Apply all velocity BCs: physical (Module I) + outlet (assumption)."""
    apply_velocity_bc(u, v, u_inf, v_inf, is_solid)
    apply_outlet_bc(u, v)


def apply_intermediate_velocity_bc(u_star: np.ndarray, v_star: np.ndarray,
                                   u_inf: float, v_inf: float,
                                   is_solid: np.ndarray) -> None:
    """Apply BCs to intermediate velocity V*.

    Kim & Moin (1985) §2: V* should satisfy the same boundary conditions
    as V^(n+1) at physical boundaries for consistency of the fractional-step
    method.
    """
    apply_all_velocity_bc(u_star, v_star, u_inf, v_inf, is_solid)


# ==============================================================================
# SECTION 2: Pressure Boundary Conditions
#
# The AAT1 assignment specifies velocity at the outer boundaries but does
# NOT explicitly specify pressure boundary conditions.  The following
# pressure BCs are IMPLEMENTATION ASSUMPTIONS required for numerical closure.
# ==============================================================================

def apply_pressure_far_field_bc(p: np.ndarray) -> None:
    """Set gauge pressure to zero on left, bottom, top boundaries.

    IMPLEMENTATION ASSUMPTION — far-field pressure reference.
    See docs/assumptions.md.
    AAT1 specifies velocity at these boundaries, not pressure.
    p_gauge = 0 is chosen as a pressure reference value.
    """
    p[0, :] = 0.0   # LEFT
    p[:, 0] = 0.0   # BOTTOM
    p[:, -1] = 0.0  # TOP


def apply_pressure_outlet_bc(p: np.ndarray) -> None:
    """Apply pressure outlet BC at RIGHT boundary.

    IMPLEMENTATION ASSUMPTION — outlet pressure. See docs/assumptions.md.
    dp/dx = 0 at x = X_MAX (Neumann zero-gradient).
    """
    p[-1, :] = p[-2, :]


@njit
def apply_pressure_wall_bc(p: np.ndarray,
                           is_solid: np.ndarray,
                           is_fluid: np.ndarray) -> None:
    """Apply pressure BC at the airfoil wall.

    Pressure wall BC derived from projection equation (Kim & Moin 1985 §2).

    From the fractional-step correction:
        V^(n+1) = V* - (dt/rho) * grad(p^(n+1))

    At the impermeable wall:
        V^(n+1) · n_hat = 0

    Therefore:
        dp/dn|_wall = (rho/dt) * (V* · n_hat)

    With no-slip applied to V* (following Kim & Moin 1985), the wall-normal
    component of V* is approximately zero at solid cells, yielding:
        dp/dn ≈ 0

    This is a DERIVED result, not a hardcoded assumption.

    Implementation: for each solid cell, extrapolate pressure from the
    nearest fluid neighbour (zero-gradient in the wall-normal direction).
    Vectorized using a fast JIT compiled loop to avoid temporary allocations.
    """
    Nx, Ny = p.shape
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if is_solid[i, j]:
                if is_fluid[i+1, j]:
                    p[i, j] = p[i+1, j]
                elif is_fluid[i-1, j]:
                    p[i, j] = p[i-1, j]
                elif is_fluid[i, j+1]:
                    p[i, j] = p[i, j+1]
                elif is_fluid[i, j-1]:
                    p[i, j] = p[i, j-1]


def apply_pressure_bcs(p: np.ndarray,
                       is_fluid: np.ndarray,
                       dx: float, dy: float) -> np.ndarray:
    """Apply ALL pressure boundary conditions.

    This is the single entry point called by the pressure solver.
    The dx, dy arguments are accepted for interface compatibility but
    are not needed by the current zero-gradient implementations.

    Returns the modified pressure array (same object, modified in-place).
    """
    is_solid = ~is_fluid
    apply_pressure_far_field_bc(p)
    apply_pressure_outlet_bc(p)
    apply_pressure_wall_bc(p, is_solid, is_fluid)
    return p


def apply_pressure_bc(p: np.ndarray,
                      is_solid: np.ndarray,
                      is_fluid: np.ndarray) -> None:
    """Apply all pressure boundary conditions (alternative interface).

    Provided for callers that pass is_solid/is_fluid directly.
    """
    apply_pressure_far_field_bc(p)
    apply_pressure_outlet_bc(p)
    apply_pressure_wall_bc(p, is_solid, is_fluid)
