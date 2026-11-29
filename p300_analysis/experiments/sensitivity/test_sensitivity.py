import unittest

import numpy as np
import pandas as pd

from p300_analysis.experiments.sensitivity import main  # Добавляет пути к модулям проекта.
from sensitivity.analysis import SAMPLE_COLUMNS, compare_conditions, epoch_variants, snr_samples


class SensitivityTests(unittest.TestCase):
    def test_actual_contrast_uses_reference_from_each_transition(self):
        records = [
            dict(X=28, Y_tri=30, Z=32),
            dict(X=30, Y_tri=30, Z=32),
            dict(X=28, Y_tri=27, Z=32),
        ]
        metadata = pd.DataFrame({
            "direction": ["+a", "+a"],
            "dE": [3, 3],
            "transition": ["to_test", "to_reference"],
            "test_json_index": [1, 1],
        }, index=[7, 11])
        variants = epoch_variants(metadata, records)
        self.assertEqual(variants.index.tolist(), [0, 1])
        self.assertEqual(variants.nominal_dE.tolist(), [3, 3])
        self.assertEqual(variants.actual_dE.nunique(), 2)

    def test_snr_is_computed_after_averaging_and_excludes_onset_from_noise(self):
        times = np.array([-.2, -.1, 0, .1, .2])
        signals = np.array([[1, -1, 100, 2, 0], [1, -1, 100, 4, 0], [1, -1, 100, 5, 0]])
        variants = pd.DataFrame({
            "direction": ["+a"] * 3,
            "nominal_dE": [3] * 3,
            "actual_dE": [3.1, 3.1, 3.2],
        })
        samples = snr_samples(signals, times, variants, (.08, .12))
        self.assertEqual(samples.n_epochs.tolist(), [2, 1])
        self.assertEqual(samples.snr_linear.tolist(), [9, 25])

    def test_missing_variants_and_holm_correction(self):
        samples = pd.DataFrame([
            (direction, nominal, nominal + index / 10, 5, value)
            for direction, nominal, values in [
                ("+a", 3, [1, 1.1, .9, 1.2]),
                ("+a", 6, [20, 20.1, 19.9, 20.2]),
                ("+a", 9, [5]),
                ("-a", 3, [1, 1]),
                ("-a", 6, [1, 1]),
            ]
            for index, value in enumerate(values)
        ], columns=SAMPLE_COLUMNS)
        conditions, pairs = compare_conditions(samples, .05)
        self.assertEqual(len(conditions), 20)
        self.assertEqual(len(pairs), 40)
        self.assertAlmostEqual(conditions.iloc[0].mean_snr_linear, 1.05)
        self.assertEqual(pairs.p_raw.count(), 1)
        self.assertEqual(pairs.iloc[0].status, "significant")
        self.assertAlmostEqual(pairs.iloc[0].p_holm, 40 * pairs.iloc[0].p_raw)
        self.assertEqual(pairs.iloc[1].status, "insufficient_variants")
        self.assertEqual(pairs[pairs.direction == "-a"].iloc[0].status, "undefined_test")
        fig = main.plot_heatmap(conditions, pairs, 0, "test", "to_test", .05)
        try:
            self.assertEqual(len(fig.axes), 4)
            self.assertEqual(fig.axes[0].images[0].get_array()[0, 1], 3)
            self.assertEqual(fig.axes[0].images[0].get_array()[1, 0], 3)
        finally:
            main.plt.close(fig)


if __name__ == "__main__":
    unittest.main()
