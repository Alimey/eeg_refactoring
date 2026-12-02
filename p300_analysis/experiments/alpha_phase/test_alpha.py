"""Regression tests for the SSD decomposition."""

import unittest

import mne
import numpy as np

from p300_analysis.experiments.alpha_phase.alpha import dominant_alpha_peak, fit_alpha_ssd


class AlphaSsdTests(unittest.TestCase):
    def test_alpha_peak_ignores_gaps_and_out_of_band_power(self):
        time = np.arange(128 * 16) / 128
        source = np.sin(2 * np.pi * 11.25 * time) + 10 * np.sin(2 * np.pi * 5 * time)
        source[768:1024] = np.nan
        self.assertEqual(dominant_alpha_peak(source, [(0, 768), (1024, len(source))], 128), 11.25)

    def test_isolates_alpha_from_both_flanks_with_duplicate_channels(self):
        rng = np.random.default_rng(42)
        times = np.arange(4096) / 128
        sources = np.sin(2 * np.pi * np.array([10, 7, 13])[:, None] * times)
        sources += 0.05 * rng.normal(size=sources.shape)
        mixing = np.array([[1., 1., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 0.]])
        info = mne.create_info(["O1", "O2", "C3", "C4"], 128, "eeg")
        raw = mne.io.RawArray(mixing @ sources * 1e-6, info, verbose=False)
        filters, patterns, ratios = fit_alpha_ssd(raw)
        self.assertEqual(filters.shape, (4, 3))
        self.assertEqual(patterns.shape, filters.shape)
        self.assertGreater(ratios[0], ratios[1])
        self.assertGreater(abs(np.corrcoef(filters[:, 0] @ raw.get_data(), sources[0])[0, 1]), 0.99)


if __name__ == "__main__":
    unittest.main()
