import numpy as np
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GRID_LEVELS, GEOMETRY_FILE, X_MIN, X_MAX, Y_MIN, Y_MAX
from geometry import load_airfoil, classify_cells
from pressure_solver import solve_pressure_sor
from boundary_conditions import apply_pressure_bcs

def main():
    print("PHASE 2: NACA WALL PRESSURE AUDIT (STENCIL ANALYSIS)")
    print("-" * 50)
    
    grid_params = GRID_LEVELS['coarse']
    Nx, Ny = grid_params['Nx'], grid_params['Ny']
    dx, dy = grid_params['dx'], grid_params['dy']
    x = np.linspace(X_MIN, X_MAX, Nx)
    y = np.linspace(Y_MIN, Y_MAX, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    print(f"Grid: {Nx}x{Ny}, dx={dx:.4f}")
    
    airfoil = load_airfoil(GEOMETRY_FILE)
    is_fluid, is_solid, _ = classify_cells(x, y, airfoil)
    
    n_solid = np.sum(is_solid)
    n_fluid = np.sum(is_fluid)
    print(f"Cells: {n_fluid} fluid, {n_solid} solid")
    
    rhs = np.zeros((Nx, Ny))
    p_init = np.ones((Nx, Ny))  # Non-zero initial guess
    
    omega = 1.98
    max_iter = 50000
    tol = 1e-8
    
    print(f"\nParameters: omega={omega}, max_iter={max_iter}, tol={tol}")
    
    def bc_func(p_arr):
        apply_pressure_bcs(p_arr, is_fluid, dx, dy)
        
    t0 = time.time()
    p_numba, it_numba, res_numba, conv_numba = solve_pressure_sor(
        rhs, p_init, dx, dy, is_fluid,
        omega=omega, max_iter=max_iter, tol=tol,
        bc_func=bc_func, check_interval=100
    )
    t1 = time.time()
    
    # To see the unnormalized residual, compute it manually
    lap = (p_numba[2:, 1:-1] - 2.0 * p_numba[1:-1, 1:-1] + p_numba[:-2, 1:-1]) / dx**2 + \
          (p_numba[1:-1, 2:] - 2.0 * p_numba[1:-1, 1:-1] + p_numba[1:-1, :-2]) / dy**2
    fluid_mask = (
        is_fluid[1:-1, 1:-1] &
        is_fluid[2:, 1:-1] &
        is_fluid[:-2, 1:-1] &
        is_fluid[1:-1, 2:] &
        is_fluid[1:-1, :-2]
    )
    res_abs = np.linalg.norm(lap[fluid_mask] - rhs[1:-1, 1:-1][fluid_mask])
    
    print(f"\nSolve Time: {t1-t0:.2f}s")
    print(f"Iterations: {it_numba}")
    print(f"Final Normalized L2 Residual: {res_numba:.3e}")
    print(f"Final Absolute L2 Residual: {res_abs:.3e}")
    print(f"Converged: {conv_numba}")
    
    err = np.max(np.abs(p_numba[is_fluid]))
    print(f"Max absolute value in fluid (should approach 0): {err:.3e}")

if __name__ == "__main__":
    main()
