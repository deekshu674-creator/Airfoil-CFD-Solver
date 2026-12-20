import numpy as np
import time
import sys
import os

# Add parent dir to path to import solver
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pressure_solver import solve_pressure_sor

def analytical_pressure(x, y):
    """Manufactured solution: p(x,y) = sin(pi*x) * sin(pi*y)"""
    return np.np.sin(np.pi * x) * np.sin(np.pi * y)

def analytical_rhs(x, y):
    """Laplacian of manufactured solution: -2*pi^2 * sin(pi*x) * sin(pi*y)"""
    return -2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)

def serial_sor(rhs, p_init, dx, dy, omega, max_iter, tol):
    """Pure Python, point-by-point serial SOR solver."""
    Nx, Ny = p_init.shape
    p = p_init.copy()
    dx2, dy2 = dx**2, dy**2
    denom = 2.0 * (dx2 + dy2)
    
    # Pre-scale RHS as done in Numba version
    rhs_scaled = rhs * (dx2 * dy2) / denom
    
    for n in range(max_iter):
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                p_GS = (dy2 * (p[i+1, j] + p[i-1, j]) + dx2 * (p[i, j+1] + p[i, j-1])) / denom - rhs_scaled[i, j]
                p[i, j] = (1.0 - omega) * p[i, j] + omega * p_GS
                
        # Calculate AAT1 L2 residual every 100 iterations
        if n % 100 == 0 or n == max_iter - 1:
            lap = (p[2:, 1:-1] - 2*p[1:-1, 1:-1] + p[:-2, 1:-1]) / dx2 + \
                  (p[1:-1, 2:] - 2*p[1:-1, 1:-1] + p[1:-1, :-2]) / dy2
            residual = lap - rhs[1:-1, 1:-1]
            L2_res = np.sqrt(np.sum(residual**2))
            L2_rhs = np.sqrt(np.sum(rhs[1:-1, 1:-1]**2))
            norm_res = L2_res / max(L2_rhs, 1e-10)
            
            if norm_res <= tol:
                print(f"Serial SOR converged in {n} iterations. L2 Res: {norm_res:.3e}")
                return p, n, norm_res
                
    print(f"Serial SOR FAILED to converge. L2 Res: {norm_res:.3e}")
    return p, max_iter, norm_res


def main():
    print("PHASE 0: PRESSURE SOLVER VALIDATION")
    print("-" * 50)
    
    Nx, Ny = 51, 51
    x = np.linspace(0, 1, Nx)
    y = np.linspace(0, 1, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    
    print(f"Grid: {Nx}x{Ny}, dx={dx:.4f}, dy={dy:.4f}")
    
    p_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    rhs = -2.0 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    
    p_init = np.zeros_like(p_exact)
    p_init[0, :] = p_exact[0, :]
    p_init[-1, :] = p_exact[-1, :]
    p_init[:, 0] = p_exact[:, 0]
    p_init[:, -1] = p_exact[:, -1]
    
    omega = 1.70
    max_iter = 20000
    tol = 1e-8
    
    print(f"\nParameters: omega={omega}, max_iter={max_iter}, tol={tol}")
    
    print("\nRunning Serial SOR...")
    t0 = time.time()
    p_serial, it_serial, res_serial = serial_sor(rhs, p_init, dx, dy, omega, max_iter, tol)
    t1 = time.time()
    print(f"Serial Time: {t1-t0:.2f}s")
    
    print("\nRunning Numba Red-Black SOR...")
    is_fluid = np.ones((Nx, Ny), dtype=bool)
    
    def dirichlet_bc(p_arr, *args):
        p_arr[0, :] = p_exact[0, :]
        p_arr[-1, :] = p_exact[-1, :]
        p_arr[:, 0] = p_exact[:, 0]
        p_arr[:, -1] = p_exact[:, -1]
        
    t0 = time.time()
    p_numba, iter_numba, res_numba, conv_numba = solve_pressure_sor(
        rhs, p_init.copy(), dx, dy, is_fluid,
        omega=omega, max_iter=max_iter, tol=tol,
        bc_func=dirichlet_bc, check_interval=100
    )
    t1 = time.time()
    print(f"Numba Time: {t1-t0:.2f}s")
    print(f"Numba Final Residual: {res_numba:.3e}")
    
    diff = np.max(np.abs(p_serial - p_numba))
    print(f"\nMax difference between Serial and Numba solutions: {diff:.3e}")
    
    err_serial = np.max(np.abs(p_serial - p_exact))
    err_numba = np.max(np.abs(p_numba - p_exact))
    print(f"Max error vs exact solution (Serial): {err_serial:.3e}")
    print(f"Max error vs exact solution (Numba): {err_numba:.3e}")

if __name__ == "__main__":
    main()
