"""Регрессия выбора PCA-размерности для ICA."""

import unittest

import mne
import numpy as np

from p300_analysis.experiments.alpha_phase.alpha import fit_alpha_ica


def raw_with_variances(variances):
    sfreq = 128
    times = np.arange(16 * sfreq) / sfreq
    frequencies = np.array([4, 10, 21, 7])
    data = 1e-6 * np.sqrt(variances)[:, None] * np.sin(2 * np.pi * frequencies[:, None] * times)
    info = mne.create_info(["Fz", "Oz", "Cz", "Pz"], sfreq, "eeg")
    return mne.io.RawArray(data, info, verbose=False)


class AlphaIcaTests(unittest.TestCase):
    def test_keeps_weaker_sources_when_first_pca_component_explains_over_99_percent(self):
        raw = raw_with_variances([0.99768, 0.002, 0.00032, 1e-10])
        ica = fit_alpha_ica(raw)
        self.assertEqual(ica.n_components_, 3)
        self.assertTrue(np.isfinite(ica.get_sources(raw).get_data()).all())

    def test_preserves_99_percent_cutoff_for_nondominant_first_component(self):
        raw = raw_with_variances([0.75, 0.247, 0.002, 0.001])
        self.assertEqual(fit_alpha_ica(raw).n_components_, 2)

    def test_reports_when_there_are_too_few_stable_components(self):
        for variances, n_stable in [([1, 1e-9, 0, 0], 1), ([0, 0, 0, 0], 0)]:
            with self.subTest(variances=variances):
                with self.assertRaisesRegex(ValueError, rf"{n_stable} устойчивых PCA"):
                    fit_alpha_ica(raw_with_variances(variances))


if __name__ == "__main__":
    unittest.main()
