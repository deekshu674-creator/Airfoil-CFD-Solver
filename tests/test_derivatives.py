import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finite_difference import ddx, ddy

class TestDerivatives(unittest.TestCase):
    def test_ddx_ddy_accuracy(self):
        # Test first derivatives against phi(x,y) = sin(x) + cos(y)
        # dphi/dx = cos(x), dphi/dy = -sin(y)
        
        def compute_error(Nx, Ny, Lx, Ly):
            dx = Lx / (Nx - 1)
            dy = Ly / (Ny - 1)
            x = np.linspace(0, Lx, Nx)
            y = np.linspace(0, Ly, Ny)
            X, Y = np.meshgrid(x, y, indexing='ij')
            
            phi = np.sin(X) + np.cos(Y)
            
            dphi_dx_analytical = np.cos(X)[1:-1, 1:-1]
            dphi_dy_analytical = -np.sin(Y)[1:-1, 1:-1]
            
            dphi_dx_num = ddx(phi, dx)
            dphi_dy_num = ddy(phi, dy)
            
            err_x = np.max(np.abs(dphi_dx_num - dphi_dx_analytical))
            err_y = np.max(np.abs(dphi_dy_num - dphi_dy_analytical))
            
            return err_x, err_y
            
        # Compute errors for h=0.1
        err_x_1, err_y_1 = compute_error(11, 11, 1.0, 1.0)
        
        # Compute errors for h=0.05
        err_x_2, err_y_2 = compute_error(21, 21, 1.0, 1.0)
        
        # Check second-order convergence (ratio should be ~4)
        ratio_x = err_x_1 / err_x_2
        ratio_y = err_y_1 / err_y_2
        
        self.assertAlmostEqual(ratio_x, 4.0, delta=0.5)
        self.assertAlmostEqual(ratio_y, 4.0, delta=0.5)

if __name__ == '__main__':
    unittest.main()
