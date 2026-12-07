"""Выбор пары P100 → негативный пик по среднему ERP."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from peaks import detect_subject_peak_pair

TIMES = np.arange(-200, 800, 1000 / 512)


def wave(*components):
    return sum(a * np.exp(-((TIMES - c) / w) ** 2 / 2) for c, w, a in components)


class PeakPairTests(unittest.TestCase):
    def test_typical_response(self):
        sign, p100, negative = detect_subject_peak_pair(wave((100, 12, 1), (145, 15, -1.5), (200, 25, .3)), TIMES)
        self.assertEqual(sign, 1.)
        self.assertAlmostEqual(p100, 100, delta=4)
        self.assertAlmostEqual(negative, 145, delta=4)

    def test_negative_peak_is_first_trough_after_p100(self):
        # Более глубокий поздний минимум после промежуточного подъёма не берётся.
        erp = wave((88, 8, .3), (120, 10, -.3), (160, 10, .12), (190, 9, -.45))
        sign, p100, negative = detect_subject_peak_pair(erp, TIMES)
        self.assertEqual(sign, 1.)
        self.assertAlmostEqual(p100, 88, delta=4)
        self.assertAlmostEqual(negative, 120, delta=4)

    def test_small_ripple_does_not_block_pair(self):
        erp = wave((100, 12, 1), (145, 15, -1.5), (122, 3, .05))
        _, p100, negative = detect_subject_peak_pair(erp, TIMES)
        self.assertAlmostEqual(p100, 100, delta=4)
        self.assertAlmostEqual(negative, 145, delta=6)


if __name__ == "__main__":
    unittest.main()
