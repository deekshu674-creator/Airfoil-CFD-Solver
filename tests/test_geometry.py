import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import load_airfoil
from config import GEOMETRY_FILE

class TestGeometry(unittest.TestCase):
    def test_naca0012_geometry(self):
        if not os.path.exists(GEOMETRY_FILE):
            self.skipTest(f"Geometry file {GEOMETRY_FILE} not found.")

        airfoil = load_airfoil(str(GEOMETRY_FILE))

        # chord ≈ 0.100 m
        self.assertAlmostEqual(airfoil.chord, 0.100, places=3)

        # LE at approximately (0, 0)
        self.assertAlmostEqual(airfoil.le_pos[0], 0.0, places=3)
        self.assertAlmostEqual(airfoil.le_pos[1], 0.0, places=3)

        # TE at approximately (0.1, 0)
        self.assertAlmostEqual(airfoil.te_pos[0], 0.1, places=3)
        self.assertAlmostEqual(abs(airfoil.te_pos[1]), 0.0, places=3)

        # Number of raw data points is 1001
        self.assertEqual(len(airfoil.x_raw), 1001)

        # x_phys bounds: min ≈ 0.0, max ≈ 0.1
        self.assertAlmostEqual(np.min(airfoil.x_phys), 0.0, places=4)
        self.assertAlmostEqual(np.max(airfoil.x_phys), 0.1, places=4)

        # Upper surface y values are >= 0
        self.assertTrue(np.all(airfoil.y_upper >= -1e-6))

        # Lower surface y values are <= 0
        self.assertTrue(np.all(airfoil.y_lower <= 1e-6))

if __name__ == '__main__':
    unittest.main()
