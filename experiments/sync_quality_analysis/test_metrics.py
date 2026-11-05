from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from event_alignment import Alignment
from sync_quality_analysis.metrics import synchronization_metrics


class SynchronizationMetricsTests(unittest.TestCase):
    def test_residual_clock_and_unmatched_metrics(self):
        alignment = Alignment(
            eeg_indices=np.array([1, 2, 4]),
            json_indices=np.array([0, 2, 3]),
            residual_ms=np.array([-2.0, 0.0, 3.0]),
            clock_rate=1.0000025,
        )
        summary, pairs, unmatched = synchronization_metrics(
            1, "recording", np.arange(6) * 1000.0,
            np.arange(5) * 1000.0, alignment,
        )
        self.assertEqual(summary["eeg_matched"], 3)
        self.assertEqual(summary["json_matched"], 3)
        self.assertEqual(summary["eeg_unmatched_before"], 1)
        self.assertEqual(summary["eeg_unmatched_inside"], 1)
        self.assertEqual(summary["eeg_unmatched_after"], 1)
        self.assertEqual(summary["json_unmatched_before"], 0)
        self.assertEqual(summary["json_unmatched_inside"], 1)
        self.assertEqual(summary["json_unmatched_after"], 1)
        self.assertAlmostEqual(summary["residual_median_abs_ms"], 2.0)
        self.assertAlmostEqual(summary["residual_max_abs_ms"], 3.0)
        self.assertAlmostEqual(summary["clock_drift_ppm"], 2.5)
        self.assertAlmostEqual(summary["clock_drift_ms_per_hour"], 9.0)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(len(unmatched), 5)
        self.assertEqual(set(unmatched["position"]), {"before", "inside", "after"})


if __name__ == "__main__":
    unittest.main()
