"""
Pressure Solver Module

This module implements the pressure-Poisson equation construction and SOR iterative solution.

MODULE III CONCEPT: Solution of elliptic finite-difference equations using relaxation (SOR).
The mathematical foundation is Young (1954).
Grid convention: arrays (Nx, Ny), phi[i,j] at (x[i], y[j]).

PERFORMANCE NOTE:
    The SOR uses slice-based red-black updates instead of boolean-mask indexing.
    Red cells: (i+j) even  →  (even_i, even_j) ∪ (odd_i, odd_j)
    Black cells: (i+j) odd →  (even_i, odd_j) ∪ (odd_i, even_j)
    All interior cells (including the small number of solid cells) are updated,
    then BCs overwrite solid cells — mathematically equivalent to masking but ~100× faster.
"""

import numpy as np
from numba import njit, prange
from finite_difference import divergence
from config import VELOCITY_EPSILON as epsilon
from boundary_conditions import apply_pressure_bcs


def poisson_rhs(u_star: np.ndarray, v_star: np.ndarray, rho: float, dt: float, dx: float, dy: float) -> np.ndarray:
    """
    Construct the RHS of the pressure-Poisson equation.

    From the projection/fractional-step method:
      u^(n+1) = u* - (dt/rho) dp/dx
      v^(n+1) = v* - (dt/rho) dp/dy

    Applying divergence-free condition du^(n+1)/dx + dv^(n+1)/dy = 0:
      Laplacian(p) = (rho/dt) * (du*/dx + dv*/dy)

    RHS[i,j] = (rho/dt) * divergence(u_star, v_star)

    Args:
        u_star: Intermediate x-velocity array of shape (Nx, Ny).
        v_star: Intermediate y-velocity array of shape (Nx, Ny).
        rho: Fluid density.
        dt: Time step size.
        dx: Grid spacing in x-direction.
        dy: Grid spacing in y-direction.

    Returns:
        rhs: Full (Nx, Ny) array with RHS computed at interior points.
             Boundary values of RHS are zero.
    """
    Nx, Ny = u_star.shape
    rhs = np.zeros((Nx, Ny), dtype=u_star.dtype)

    # divergence returns (Nx-2, Ny-2) interior points
    rhs[1:-1, 1:-1] = (rho / dt) * divergence(u_star, v_star, dx, dy)

    return rhs


@njit(parallel=True)
def _sor_sweep_color(p, rhs_scaled, dx2, dy2, denom, omega, color):
    Nx, Ny = p.shape
    for i in prange(1, Nx - 1):
        for j in range(1, Ny - 1):
            if (i + j) % 2 == color:
                p_GS = (
                    dy2 * (p[i+1, j] + p[i-1, j]) +
                    dx2 * (p[i, j+1] + p[i, j-1])
                ) / denom - rhs_scaled[i, j]
                p[i, j] = (1.0 - omega) * p[i, j] + omega * p_GS


def solve_pressure_sor(rhs, p_init, dx, dy, is_fluid,
                       omega=1.70, max_iter=20000, tol=1e-8,
                       bc_func=None, check_interval=100):
    """
    Solve the pressure-Poisson equation using SOR (Young 1954).

    The discretized Poisson equation at interior point (i,j):
      (p[i+1,j] - 2p[i,j] + p[i-1,j])/dx² + (p[i,j+1] - 2p[i,j] + p[i,j-1])/dy² = rhs[i,j]

    SOR relaxation (Young 1954):
      p_new[i,j] = (1 - ω) p_old[i,j] + ω p_GS[i,j]

    IMPLEMENTATION NOTE: Red-black ordering with slice-based vectorised updates.
    This is mathematically equivalent to point-by-point Gauss-Seidel with SOR
    but runs ~100× faster in NumPy by avoiding boolean-mask indexing.

    Args:
        rhs:       Right-hand side, shape (Nx, Ny).
        p_init:    Initial guess for pressure, shape (Nx, Ny).
        dx, dy:    Grid spacings.
        is_fluid:  Boolean mask, shape (Nx, Ny).
        omega:     SOR relaxation factor (1 < ω < 2).
        max_iter:  Maximum SOR iterations.
        tol:       Relative residual tolerance.
        bc_func:   Optional callable(p) → None that applies BCs in-place.
                   Defaults to the CFD-specific apply_pressure_bcs.
        check_interval: How often to check residual convergence.

    Returns:
        p:             Solved pressure field, shape (Nx, Ny).
        n_iterations:  Number of iterations performed.
        final_residual: Final relative L2 residual.
        converged:     Boolean.
    """
    p = p_init.copy()
    Nx, Ny = p.shape

    # Default BC function
    if bc_func is None:
        bc_func = lambda p_arr: apply_pressure_bcs(p_arr, is_fluid, dx, dy)

    # Precompute coefficients
    dx2 = dx * dx
    dy2 = dy * dy
    denom = 2.0 * (dx2 + dy2)

    # Pre-scale the RHS for the GS formula:
    # p_GS = [dy²(pe+pw) + dx²(pn+ps)] / denom  -  dx²dy²·rhs / denom
    rhs_scaled = (dx2 * dy2 * rhs) / denom

    converged = False
    final_residual = 0.0
    n_iterations = 0

    for n_iter in range(1, max_iter + 1):
        n_iterations = n_iter

        # Red sweep  (cells where (i+j) is even)
        _sor_sweep_color(p, rhs_scaled, dx2, dy2, denom, omega, color=0)
        bc_func(p)

        # Black sweep (cells where (i+j) is odd)
        _sor_sweep_color(p, rhs_scaled, dx2, dy2, denom, omega, color=1)
        bc_func(p)

        # Residual check
        if n_iter % check_interval == 0 or n_iter == max_iter:
            # Compute Laplacian(p) - rhs at interior fluid points
            lap = (
                (p[2:, 1:-1] - 2.0 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / dx2 +
                (p[1:-1, 2:] - 2.0 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dy2
            )
            # Restrict to strictly fluid interior (exclude cells adjacent to wall)
            # where the 5-point Laplacian stencil would include an extrapolated p_solid.
            fluid_interior = (
                is_fluid[1:-1, 1:-1] &
                is_fluid[2:, 1:-1] &
                is_fluid[:-2, 1:-1] &
                is_fluid[1:-1, 2:] &
                is_fluid[1:-1, :-2]
            )
            res = lap[fluid_interior] - rhs[1:-1, 1:-1][fluid_interior]
            rhs_fluid = rhs[1:-1, 1:-1][fluid_interior]

            norm_res = np.linalg.norm(res)
            norm_rhs = np.linalg.norm(rhs_fluid)

            final_residual = norm_res / max(norm_rhs, epsilon)

            if final_residual < tol:
                converged = True
                break

    return p, n_iterations, final_residual, converged
