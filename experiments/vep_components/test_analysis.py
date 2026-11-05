"""Проверки меток переходов, весов условий и пропусков пиков."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd

from vep_components import settings as cfg
from vep_components.analysis import balanced_views, cell_averages, compare_components, transition_labels
from vep_components.main import prepare_channels


class AnalysisTests(unittest.TestCase):
    def test_return_transition_uses_previous_test_not_next(self):
        records = [dict(type="Reference"), dict(type="Test", direction="+a", dE=3),
                   dict(type="Reference", direction="-b", dE=6),
                   dict(type="Test", direction="-b", dE=6),
                   dict(type="input_end"), dict(type="Reference"),
                   dict(type="Test", direction="+a", dE=3), dict(type="Test", direction="+a", dE=3)]
        labels = transition_labels(pd.DataFrame({"json_index": range(8)}), records, ["+a", "-b"], [3, 6])
        self.assertEqual(labels[1], ("to_test", "+a", 3))
        self.assertEqual(labels[2], ("to_reference", "+a", 3))
        self.assertIsNone(labels[0])
        self.assertIsNone(labels[5])
        self.assertIsNone(labels[7])

    def test_equal_condition_weights_and_common_conditions(self):
        a, b, c = [("to_test", "+a", n) for n in (3, 6, 9)]
        cells, counts = cell_averages(np.array([1, 1, 1, 9])[:, None, None], [a, a, a, b])
        self.assertEqual(counts[a], 3)
        subjects = [dict(cells={**cells, c: np.array([[100.]])}),
                    dict(cells={a: np.array([[3.]]), b: np.array([[7.]])})]
        views, selection = balanced_views(subjects, "to_test", ["+a"], [3, 6, 9])
        np.testing.assert_allclose(views["all"].ravel(), [5, 5])
        self.assertFalse(next(row for row in selection if row["nominal_dE"] == 9)["included"])

    def test_flat_subject_has_no_peak_and_topography_excludes_self(self):
        times = np.arange(-200., 802., 2.)
        pulse = np.exp(-0.5 * ((times - 100) / 12) ** 2)
        patterns = np.array([[1, 0, -1, 0], [1, -1, 0, 0], [0, 0, 0, 0]])
        waves = patterns[:, :, None] * pulse
        with patch.object(cfg, "CANDIDATE_WINDOWS", [("P100", 70, 130, 1)]):
            _, peaks, summary, _ = compare_components(waves, times, [0], ["a", "b", "flat"])
        self.assertEqual(summary.iloc[0].n_detected, 2)
        self.assertEqual(summary.iloc[0].n_subjects, 3)
        self.assertFalse(peaks.iloc[2].detected)
        self.assertTrue(np.isnan(peaks.iloc[2].latency_ms))
        self.assertAlmostEqual(peaks.iloc[0].topography_r_others, 0.5)
        self.assertAlmostEqual(peaks.iloc[1].topography_r_others, 0.5)

    def test_automatic_windows_find_positive_and_negative_peaks(self):
        times = np.arange(-200., 802., 2.)
        wave = np.exp(-0.5 * ((times - 100) / 10) ** 2) - np.exp(-0.5 * ((times - 160) / 12) ** 2)
        with patch.object(cfg, "CANDIDATE_WINDOWS", None):
            windows, _, summary, _ = compare_components(wave[None, None], times, [0], ["a"])
        self.assertEqual([w["polarity"] for w in windows], [1, -1])
        np.testing.assert_allclose(summary.latency_median_ms, [100, 160], atol=2)

    def test_monotonic_window_is_not_reported_as_peak(self):
        times = np.arange(-200., 802., 2.)
        wave = np.exp(-0.5 * ((times - 180) / 20) ** 2)
        with patch.object(cfg, "CANDIDATE_WINDOWS", [("P100", 80, 130, 1)]):
            _, peaks, _, _ = compare_components(wave[None, None], times, [0], ["a"])
        self.assertFalse(peaks.iloc[0].detected)

    def test_channel_order_and_reference_are_identical(self):
        key = ("to_test", "+a", 3)
        channels = ["O1", "Oz", "O2", "Fz"]
        values = np.arange(12.).reshape(4, 3)
        subjects = [dict(info=mne.create_info(channels, 500, "eeg"), times=np.arange(3), cells={key: values}),
                    dict(info=mne.create_info(channels[::-1], 500, "eeg"), times=np.arange(3), cells={key: values[::-1]})]
        _, _, roi = prepare_channels(subjects)
        self.assertEqual(roi, [0, 1, 2])
        np.testing.assert_allclose(subjects[0]["cells"][key], subjects[1]["cells"][key])
        np.testing.assert_allclose(subjects[0]["cells"][key].mean(axis=0), 0)


if __name__ == "__main__":
    unittest.main()
