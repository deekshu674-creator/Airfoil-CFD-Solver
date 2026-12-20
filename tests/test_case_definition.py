import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cases import get_case, get_result_dir_name, ALL_CASES

class TestCaseDefinition(unittest.TestCase):
    def test_case_values(self):
        """Verify all 9 cases match the AAT1 specification exactly."""
        expected = {
            'C1': (0.10, 0, 34.029, 34.029, 0.000, 2.330e5),
            'C2': (0.10, 5, 34.029, 33.900, 2.966, 2.330e5),
            'C3': (0.10, 10, 34.029, 33.512, 5.909, 2.330e5),
            'C4': (0.20, 0, 68.058, 68.058, 0.000, 4.659e5),
            'C5': (0.20, 5, 68.058, 67.799, 5.932, 4.659e5),
            'C6': (0.20, 10, 68.058, 67.024, 11.818, 4.659e5),
            'C7': (0.30, 0, 102.088, 102.088, 0.000, 6.989e5),
            'C8': (0.30, 5, 102.088, 101.699, 8.898, 6.989e5),
            'C9': (0.30, 10, 102.088, 100.537, 17.727, 6.989e5),
        }

        self.assertEqual(len(ALL_CASES), 9)

        for case_id, (M, alpha, Uinf, uinf, vinf, Re) in expected.items():
            case = get_case(case_id)
            self.assertEqual(case.case_id, case_id)
            self.assertAlmostEqual(case.mach, M, places=2)
            self.assertAlmostEqual(case.alpha_deg, alpha, places=1)
            self.assertAlmostEqual(case.U_inf, Uinf, places=3)
            self.assertAlmostEqual(case.u_inf, uinf, places=3)
            self.assertAlmostEqual(case.v_inf, vinf, places=3)
            self.assertAlmostEqual(case.Re_c, Re, delta=100)

    def test_invalid_case(self):
        with self.assertRaises(ValueError):
            get_case('C10')

    def test_result_dir_name(self):
        dir_name = get_result_dir_name('C1')
        self.assertIn('C1', dir_name)
        self.assertIn('M0p10', dir_name)
        self.assertIn('A0', dir_name)

        dir_name_5 = get_result_dir_name('C5')
        self.assertIn('C5', dir_name_5)
        self.assertIn('M0p20', dir_name_5)
        self.assertIn('A5', dir_name_5)

if __name__ == '__main__':
    unittest.main()
