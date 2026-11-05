"""Потери относительно N=200: знак коэффициента, эталон и состав группы."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from epoch_count_analysis.correlations import CORRELATION_METHOD
from epoch_count_analysis.losses import correlation_losses


def summary():
    return pd.DataFrame({
        'method': [CORRELATION_METHOD] * 3, 'center': [0] * 3,
        'field': ['amp'] * 3, 'direction': ['+a'] * 3,
        'n': [20, 100, 200], 'n_subjects': [2] * 3, 'recordings': ['A;B'] * 3,
        'pearson_median': [.3, .9, .8], 'spearman_median': [-.4, -.7, -.9],
        'used_epochs_min': [20, 100, 140], 'used_epochs_max': [20, 100, 200],
    })


class CorrelationLossTests(unittest.TestCase):
    def test_absolute_deviation_handles_negative_coefficients_and_zero_at_reference(self):
        table = correlation_losses(summary(), kind='absolute_difference')
        np.testing.assert_allclose(table.pearson_loss, [.5, .1, 0])
        np.testing.assert_allclose(table.spearman_loss, [.5, .2, 0])
        self.assertTrue((table.pearson_reference == .8).all())
        self.assertTrue((table.reference_used_epochs_min == 140).all())
        self.assertTrue((table.reference_used_epochs_max == 200).all())
        self.assertTrue((table.pearson_loss_status == 'ok').all())

    def test_sign_reversal_is_not_hidden_by_absolute_strength(self):
        data = summary()
        data.loc[0, 'spearman_median'] = .9
        table = correlation_losses(data, kind='absolute_difference')
        self.assertAlmostEqual(table.spearman_loss.iloc[0], 1.8)

    def test_strength_and_relative_losses_allow_negative_improvement(self):
        table = correlation_losses(summary(), kind='strength_loss')
        np.testing.assert_allclose(table.pearson_loss, [.5, -.1, 0])
        relative = correlation_losses(summary())
        np.testing.assert_allclose(relative.pearson_loss, [62.5, -12.5, 0])
        np.testing.assert_allclose(relative.spearman_loss, [100 * .5 / .9, 100 * .2 / .9, 0])

    def test_missing_200_is_not_replaced_by_largest_available_n(self):
        table = correlation_losses(summary().iloc[:2])
        self.assertTrue(table.pearson_loss.isna().all())
        self.assertTrue((table.pearson_loss_status == 'missing_reference').all())
        self.assertTrue((table.reference_n == 200).all())

    def test_undefined_and_zero_reference_do_not_produce_fake_losses(self):
        data = summary()
        data.loc[2, 'pearson_median'] = np.nan
        data.loc[0, 'spearman_median'] = np.inf
        table = correlation_losses(data)
        self.assertTrue(table.pearson_loss.isna().all())
        self.assertTrue((table.pearson_loss_status == 'undefined_reference').all())
        self.assertEqual(table.spearman_loss_status.iloc[0], 'undefined_current')
        self.assertTrue(np.isnan(table.spearman_loss.iloc[0]))
        self.assertAlmostEqual(table.spearman_loss.iloc[1], 100 * .2 / .9)
        data.loc[2, 'pearson_median'] = 0
        relative = correlation_losses(data, kind='relative_strength_loss')
        self.assertTrue(relative.pearson_loss.isna().all())
        self.assertTrue((relative.pearson_loss_status == 'zero_reference').all())

    def test_each_center_has_its_own_reference_and_n_above_200_is_excluded(self):
        data = summary()
        other = summary()
        other.center = 1
        other.loc[2, 'pearson_median'] = .2
        extra = data.iloc[[0]].copy()
        extra.n = 250
        table = correlation_losses(pd.concat([data, other, extra]))
        self.assertNotIn(250, table.n)
        row = table[(table.center == 1) & (table.n == 20)].iloc[0]
        self.assertAlmostEqual(row.pearson_loss, -50.)

    def test_changed_cohort_and_duplicate_estimates_are_rejected(self):
        data = summary()
        data.loc[2, 'recordings'] = 'A;C'
        with self.assertRaisesRegex(ValueError, 'Состав группы'):
            correlation_losses(data)
        with self.assertRaisesRegex(ValueError, 'повторяются'):
            correlation_losses(pd.concat([summary(), summary().iloc[[0]]]))


if __name__ == '__main__':
    unittest.main()
