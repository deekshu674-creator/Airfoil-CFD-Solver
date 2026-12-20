import numpy as np
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pressure_solver import solve_pressure_sor
from boundary_conditions import apply_pressure_bcs

def analytical_pressure(x, y):
    """
    Manufactured solution satisfying CFD boundary conditions:
    Left (x=-0.3): p=0
    Bottom (y=-0.3): p=0
    Top (y=0.3): p=0
    Right (x=0.6): dp/dx = 0
    
    Let X = x + 0.3, Y = y + 0.3
    X in [0, 0.9], Y in [0, 0.6]
    p(X,Y) = (1.8*X - X^2) * np.sin(np.pi * Y / 0.6)
    """
    X = x + 0.3
    Y = y + 0.3
    return (1.8 * X - X**2) * np.sin(np.pi * Y / 0.6)

def analytical_rhs(x, y):
    X = x + 0.3
    Y = y + 0.3
    k = np.pi / 0.6
    d2p_dX2 = -2.0 * np.sin(k * Y)
    d2p_dY2 = (1.8 * X - X**2) * (-k**2 * np.sin(k * Y))
    return d2p_dX2 + d2p_dY2

def main():
    print("PHASE 1: RECTANGULAR POISSON TEST")
    print("-" * 50)
    
    Nx, Ny = 151, 101
    x = np.linspace(-0.3, 0.6, Nx)
    y = np.linspace(-0.3, 0.3, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dx = x[1] - x[0]
    
    print(f"Grid: {Nx}x{Ny}, dx={dx:.4f}")
    
    rhs = analytical_rhs(X, Y)
    p_exact = analytical_pressure(X, Y)
    
    p_init = np.zeros_like(p_exact)
    
    is_fluid = np.ones((Nx, Ny), dtype=bool)
    
    omega = 1.70
    max_iter = 50000
    tol = 1e-8
    
    print(f"\nParameters: omega={omega}, max_iter={max_iter}, tol={tol}")
    
    def bc_func(p_arr):
        apply_pressure_bcs(p_arr, is_fluid, dx, dx)
        
    t0 = time.time()
    p_numba, it_numba, res_numba, conv_numba = solve_pressure_sor(
        rhs, p_init, dx, dx, is_fluid,
        omega=omega, max_iter=max_iter, tol=tol,
        bc_func=bc_func, check_interval=100
    )
    t1 = time.time()
    
    print(f"\nSolve Time: {t1-t0:.2f}s")
    print(f"Iterations: {it_numba}")
    print(f"Final L2 Residual: {res_numba:.3e}")
    print(f"Converged: {conv_numba}")
    
    err = np.max(np.abs(p_numba - p_exact))
    print(f"Max error vs exact solution: {err:.3e}")

if __name__ == "__main__":
    main()
