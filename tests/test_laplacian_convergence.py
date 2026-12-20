import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from finite_difference import laplacian

def analytical_pressure(x, y):
    """p(x,y) = sin(pi*x) * sin(pi*y)"""
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def analytical_laplacian(x, y):
    """Laplacian = -2*pi^2 * sin(pi*x) * sin(pi*y)"""
    return -2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)

def main():
    print("PHASE 0.5: FINITE-DIFFERENCE LAPLACIAN CONVERGENCE")
    print("-" * 50)
    
    grid_sizes = [11, 21, 41, 81, 161]
    errors = []
    h_values = []
    
    print(f"{'N':<5} {'h':<10} {'L-inf Error':<15} {'Ratio (Expected 4)':<20}")
    
    for i, N in enumerate(grid_sizes):
        x = np.linspace(0, 1, N)
        y = np.linspace(0, 1, N)
        X, Y = np.meshgrid(x, y, indexing='ij')
        h = x[1] - x[0]
        
        p = analytical_pressure(X, Y)
        exact_lap = analytical_laplacian(X, Y)
        
        # Calculate numerical Laplacian
        num_lap = laplacian(p, h, h)
        
        # Interior analytical Laplacian
        exact_lap_int = exact_lap[1:-1, 1:-1]
        
        # Max error
        error = np.max(np.abs(num_lap - exact_lap_int))
        
        errors.append(error)
        h_values.append(h)
        
        if i == 0:
            print(f"{N:<5} {h:<10.4f} {error:<15.4e} {'-':<20}")
        else:
            ratio = errors[i-1] / errors[i]
            print(f"{N:<5} {h:<10.4f} {error:<15.4e} {ratio:<20.4f}")

    # Calculate overall convergence order
    order = np.polyfit(np.log(h_values), np.log(errors), 1)[0]
    print(f"\nOverall Spatial Convergence Order: {order:.4f} (Expected: 2.0000)")

if __name__ == "__main__":
    main()
