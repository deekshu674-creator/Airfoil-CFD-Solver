"""Unit tests for Cartesian grid generation and indexing utilities."""

import os
import sys
import unittest
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from grid import Grid, create_grid, get_index


class TestGridGeneration(unittest.TestCase):
    """Test suite for Grid dataclass, create_grid, and get_index functions."""

    def test_grid_levels(self):
        """Verify grid creation across all defined levels in config.GRID_LEVELS."""
        for level_name, params in config.GRID_LEVELS.items():
            with self.subTest(level=level_name):
                g = create_grid(level_name)

                # Type checks
                self.assertIsInstance(g, Grid)
                self.assertEqual(g.Nx, params["Nx"])
                self.assertEqual(g.Ny, params["Ny"])
                self.assertAlmostEqual(g.dx, params["dx"], places=10)
                self.assertAlmostEqual(g.dy, params["dy"], places=10)

                # Coordinate array shape and endpoint checks
                self.assertEqual(g.x.shape, (params["Nx"],))
                self.assertEqual(g.y.shape, (params["Ny"],))
                self.assertAlmostEqual(float(g.x[0]), config.X_MIN, places=12)
                self.assertAlmostEqual(float(g.x[-1]), config.X_MAX, places=12)
                self.assertAlmostEqual(float(g.y[0]), config.Y_MIN, places=12)
                self.assertAlmostEqual(float(g.y[-1]), config.Y_MAX, places=12)

                # Meshgrid shape and indexing='ij' checks
                self.assertEqual(g.X.shape, (params["Nx"], params["Ny"]))
                self.assertEqual(g.Y.shape, (params["Nx"], params["Ny"]))

                # Check interior point alignment: X[i, j] == x[i], Y[i, j] == y[j]
                sample_i = params["Nx"] // 3
                sample_j = params["Ny"] // 3
                self.assertEqual(g.X[sample_i, sample_j], g.x[sample_i])
                self.assertEqual(g.Y[sample_i, sample_j], g.y[sample_j])

    def test_invalid_grid_level(self):
        """Ensure requesting an invalid grid resolution level raises ValueError."""
        with self.assertRaises(ValueError):
            create_grid("ultra_fine")

    def test_get_index(self):
        """Test finding nearest index for given coordinate values."""
        g = create_grid("coarse")

        # Boundary coordinate exact matching
        self.assertEqual(get_index(config.X_MIN, g.x), 0)
        self.assertEqual(get_index(config.X_MAX, g.x), g.Nx - 1)
        self.assertEqual(get_index(config.Y_MIN, g.y), 0)
        self.assertEqual(get_index(config.Y_MAX, g.y), g.Ny - 1)

        # Coordinate in between nodes
        # For coarse grid: dx = 0.002, x[0] = -0.300, x[1] = -0.298
        self.assertEqual(get_index(-0.2996, g.x), 0)
        self.assertEqual(get_index(-0.2988, g.x), 1)

        # Out-of-bounds inputs return closest boundary index
        self.assertEqual(get_index(config.X_MIN - 1.0, g.x), 0)
        self.assertEqual(get_index(config.X_MAX + 1.0, g.x), g.Nx - 1)

        # Error cases
        with self.assertRaises(ValueError):
            get_index(0.0, np.array([]))
        with self.assertRaises(ValueError):
            get_index(0.0, g.X)


if __name__ == "__main__":
    unittest.main()
