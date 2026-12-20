import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finite_difference import laplacian

class TestLaplacian(unittest.TestCase):
    def test_laplacian_accuracy(self):
        # Test Laplacian against phi(x,y) = sin(pi*x)*sin(pi*y)
        # Analytical Laplacian = -2*pi^2*sin(pi*x)*sin(pi*y)
        
        def compute_error(Nx, Ny, Lx, Ly):
            dx = Lx / (Nx - 1)
            dy = Ly / (Ny - 1)
            x = np.linspace(0, Lx, Nx)
            y = np.linspace(0, Ly, Ny)
            X, Y = np.meshgrid(x, y, indexing='ij')
            
            phi = np.sin(np.pi * X) * np.sin(np.pi * Y)
            
            lap_analytical = -2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
            lap_analytical_interior = lap_analytical[1:-1, 1:-1]
            
            lap_num = laplacian(phi, dx, dy)
            
            err = np.max(np.abs(lap_num - lap_analytical_interior))
            return err
            
        # Compute error for h=0.1
        err_1 = compute_error(11, 11, 1.0, 1.0)
        
        # Compute error for h=0.05
        err_2 = compute_error(21, 21, 1.0, 1.0)
        
        # Check second-order convergence (ratio should be ~4)
        ratio = err_1 / err_2
        
        self.assertAlmostEqual(ratio, 4.0, delta=0.5)

if __name__ == '__main__':
    unittest.main()
