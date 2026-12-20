import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pressure_solver import solve_pressure_sor

class TestPressureSolver(unittest.TestCase):
    def test_sor_poisson(self):
        """Test SOR on manufactured Poisson problem.

        Known solution: phi(x,y) = sin(pi*x)*sin(pi*y)
        Laplacian = -2*pi^2*sin(pi*x)*sin(pi*y) = rhs
        Boundary: phi = 0 on ALL edges (Dirichlet).
        """
        Nx = 51
        Ny = 51
        dx = 1.0 / (Nx - 1)
        dy = 1.0 / (Ny - 1)

        x = np.linspace(0, 1.0, Nx)
        y = np.linspace(0, 1.0, Ny)
        X, Y = np.meshgrid(x, y, indexing='ij')

        phi_analytical = np.sin(np.pi * X) * np.sin(np.pi * Y)
        rhs = -2.0 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

        phi_initial = np.zeros((Nx, Ny))
        is_fluid = np.ones((Nx, Ny), dtype=bool)

        # Custom Dirichlet BC: phi = 0 on all boundaries
        def dirichlet_bc(p):
            p[0, :] = 0.0
            p[-1, :] = 0.0
            p[:, 0] = 0.0
            p[:, -1] = 0.0

        phi_num, n_iters, final_res, converged = solve_pressure_sor(
            rhs=rhs,
            p_init=phi_initial,
            dx=dx,
            dy=dy,
            is_fluid=is_fluid,
            omega=1.70,
            tol=1e-8,
            max_iter=20000,
            bc_func=dirichlet_bc,
        )

        # Verify SOR converges
        self.assertTrue(converged,
                        f"SOR did not converge: {n_iters} iters, residual={final_res:.3e}")

        # Verify max error is small — O(h^2) for h=0.02 gives ~O(4e-4)
        err = np.max(np.abs(phi_num[1:-1, 1:-1] - phi_analytical[1:-1, 1:-1]))
        self.assertLess(err, 0.01,
                        f"Max error {err:.6f} exceeds tolerance (iters={n_iters})")

if __name__ == '__main__':
    unittest.main()
