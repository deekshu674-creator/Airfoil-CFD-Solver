"""Unit tests for spatial finite-difference operators."""

import os
import sys
import unittest
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import finite_difference as fd


class TestFiniteDifferenceOperators(unittest.TestCase):
    """Test suite for finite-difference operators on 2-D grids."""

    def setUp(self):
        self.Nx = 41
        self.Ny = 31
        self.dx = 0.05
        self.dy = 0.04
        self.x = np.linspace(0.0, (self.Nx - 1) * self.dx, self.Nx)
        self.y = np.linspace(0.0, (self.Ny - 1) * self.dy, self.Ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

    def test_output_shapes(self):
        """Verify that all operators return shape (Nx-2, Ny-2)."""
        phi = np.sin(self.X) * np.cos(self.Y)
        u = self.X**2
        v = self.Y**2

        expected_shape = (self.Nx - 2, self.Ny - 2)
        self.assertEqual(fd.ddx(phi, self.dx).shape, expected_shape)
        self.assertEqual(fd.ddy(phi, self.dy).shape, expected_shape)
        self.assertEqual(fd.d2dx2(phi, self.dx).shape, expected_shape)
        self.assertEqual(fd.d2dy2(phi, self.dy).shape, expected_shape)
        self.assertEqual(fd.laplacian(phi, self.dx, self.dy).shape, expected_shape)
        self.assertEqual(fd.divergence(u, v, self.dx, self.dy).shape, expected_shape)
        self.assertEqual(fd.gradient_x(phi, self.dx).shape, expected_shape)
        self.assertEqual(fd.gradient_y(phi, self.dy).shape, expected_shape)

    def test_second_order_accuracy_and_convergence(self):
        """Verify second-order convergence rate on analytical harmonic test function."""
        # phi = sin(2*pi*x) * cos(3*pi*y)
        k_x = 2.0 * np.pi
        k_y = 3.0 * np.pi

        def get_errors(nx, ny, hx, hy):
            x_arr = np.linspace(0.0, (nx - 1) * hx, nx)
            y_arr = np.linspace(0.0, (ny - 1) * hy, ny)
            xm, ym = np.meshgrid(x_arr, y_arr, indexing="ij")
            p = np.sin(k_x * xm) * np.cos(k_y * ym)

            xm_int = xm[1:-1, 1:-1]
            ym_int = ym[1:-1, 1:-1]

            exact_ddx = k_x * np.cos(k_x * xm_int) * np.cos(k_y * ym_int)
            exact_ddy = -k_y * np.sin(k_x * xm_int) * np.sin(k_y * ym_int)
            exact_d2dx2 = -(k_x**2) * np.sin(k_x * xm_int) * np.cos(k_y * ym_int)
            exact_d2dy2 = -(k_y**2) * np.sin(k_x * xm_int) * np.cos(k_y * ym_int)

            err_x = np.max(np.abs(fd.ddx(p, hx) - exact_ddx))
            err_y = np.max(np.abs(fd.ddy(p, hy) - exact_ddy))
            err_xx = np.max(np.abs(fd.d2dx2(p, hx) - exact_d2dx2))
            err_yy = np.max(np.abs(fd.d2dy2(p, hy) - exact_d2dy2))

            return err_x, err_y, err_xx, err_yy

        # Coarse grid
        e_x1, e_y1, e_xx1, e_yy1 = get_errors(41, 31, self.dx, self.dy)
        # Fine grid (halved spacing)
        e_x2, e_y2, e_xx2, e_yy2 = get_errors(81, 61, self.dx / 2.0, self.dy / 2.0)

        rate_ddx = np.log2(e_x1 / e_x2)
        rate_ddy = np.log2(e_y1 / e_y2)
        rate_d2dx2 = np.log2(e_xx1 / e_xx2)
        rate_d2dy2 = np.log2(e_yy1 / e_yy2)

        # Expect rate close to 2.0 (second-order accuracy)
        self.assertAlmostEqual(rate_ddx, 2.0, delta=0.1)
        self.assertAlmostEqual(rate_ddy, 2.0, delta=0.1)
        self.assertAlmostEqual(rate_d2dx2, 2.0, delta=0.1)
        self.assertAlmostEqual(rate_d2dy2, 2.0, delta=0.1)

    def test_divergence_and_gradient(self):
        """Verify divergence of divergence-free field and gradient identity."""
        # For a linear velocity field u = 2*x + 3*y, v = 4*x - 2*y:
        # du/dx = 2, dv/dy = -2 => div(u, v) = 2 + (-2) = 0 identically.
        # Second-order central differences have zero truncation error for linear polynomials.
        u = 2.0 * self.X + 3.0 * self.Y
        v = 4.0 * self.X - 2.0 * self.Y

        div = fd.divergence(u, v, self.dx, self.dy)
        self.assertTrue(np.all(np.abs(div) < 1e-12))

        # Gradient consistency with ddx / ddy
        p = self.X**3 + self.Y**3
        np.testing.assert_allclose(fd.gradient_x(p, self.dx), fd.ddx(p, self.dx))
        np.testing.assert_allclose(fd.gradient_y(p, self.dy), fd.ddy(p, self.dy))


if __name__ == "__main__":
    unittest.main()
