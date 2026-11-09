import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from color_distance.analysis import subject_table
from color_distance.test_color_distance import synthetic_results
from stress_analysis import main as experiment
from stress_analysis.metrics import paired_statistics, stress_statistics


class StressTests(unittest.TestCase):
    def test_formula_and_scaling(self):
        x = np.array([1., 2., 4., 8.])
        y = np.array([2., 3., 7., 9.])
        factor = np.sum(x ** 2) / np.sum(x * y)
        expected = 100 * np.sqrt(np.sum((x - factor * y) ** 2) / np.sum((factor * y) ** 2))
        result = stress_statistics(x, y)
        self.assertAlmostEqual(result['stress'], expected)
        self.assertAlmostEqual(result['stress_scale'], factor)
        self.assertAlmostEqual(stress_statistics(x * 1e100, y * 1e-100)['stress'], expected)
        self.assertAlmostEqual(stress_statistics(x, 3 * x)['stress'], 0)

    def test_perfect_correlation_does_not_imply_zero_stress(self):
        x = np.arange(1., 6.)
        shifted = paired_statistics(x, x + 10)
        self.assertAlmostEqual(shifted['pearson_r'], 1)
        self.assertGreater(shifted['stress'], 0)
        nonlinear = paired_statistics(x, x ** 2)
        self.assertAlmostEqual(nonlinear['spearman_rho'], 1)
        self.assertGreater(nonlinear['stress'], 0)

    def test_same_finite_pairs_for_all_metrics(self):
        actual = paired_statistics([1, np.nan, 2, 3, 4], [2, 9, 4, np.inf, 7])
        expected = paired_statistics([1, 2, 4], [2, 4, 7])
        self.assertEqual(actual['n_points'], 3)
        for key in ('stress', 'stress_scale', 'pearson_r', 'spearman_rho'):
            self.assertAlmostEqual(actual[key], expected[key])

    def test_undefined_and_boundary_cases(self):
        for x, y, status in [([1, 2], [2, 4], 'too_few_pairs'),
                             ([-1, 2, 3], [1, 2, 3], 'negative_delta_e'),
                             ([0, 0, 0], [1, 2, 3], 'zero_vector')]:
            result = stress_statistics(x, y)
            self.assertTrue(np.isnan(result['stress']))
            self.assertEqual(result['stress_status'], status)
        result = paired_statistics([1, 1, 1], [2, 2, 2])
        self.assertAlmostEqual(result['stress'], 0)
        self.assertTrue(np.isnan(result['pearson_r']))
        self.assertTrue(np.isnan(result['spearman_rho']))
        result = stress_statistics([1, 0, 0], [0, 1, 0])
        self.assertEqual(result['stress'], 100)
        self.assertTrue(np.isnan(result['stress_scale']))

    def test_signed_amplitudes_keep_all_pairs_and_original_formula(self):
        x, y = np.array([1., 2., 3., 4.]), np.array([-1., 2., 3., 5.])
        result = paired_statistics(x, y)
        factor = np.sum(x ** 2) / np.sum(x * y)
        expected = 100 * np.linalg.norm(x - factor * y) / np.linalg.norm(factor * y)
        self.assertAlmostEqual(result['stress'], expected)
        self.assertAlmostEqual(result['stress_scale'], factor)
        self.assertEqual(result['n_points'], 4)
        self.assertEqual(result['n_negative_response'], 1)
        self.assertEqual(result['stress_status'], 'ok')
        self.assertNotAlmostEqual(result['stress'], stress_statistics(x, np.abs(y))['stress'])
        self.assertAlmostEqual(result['stress'], stress_statistics(x * 1e100, y * 1e-100)['stress'])

    def test_negative_scale_is_explicit(self):
        result = paired_statistics([1, 2, 3], [-2, -4, -6])
        self.assertAlmostEqual(result['stress'], 0)
        self.assertAlmostEqual(result['stress_scale'], -.5)
        self.assertEqual(result['stress_status'], 'negative_scale')
        self.assertEqual(result['n_negative_response'], 3)
        self.assertAlmostEqual(result['pearson_r'], -1)

    def test_signed_responses_with_zero_and_near_zero_dot_product(self):
        for y in ([1, -1, 0], [1, -1, 1e-12]):
            result = stress_statistics([1, 1, 1], y)
            self.assertAlmostEqual(result['stress'], 100)
            self.assertEqual(result['n_points'], 3)
        self.assertEqual(stress_statistics([1, 1, 1], [1, -1, 0])['stress_status'], 'orthogonal_vectors')

    def test_invalid_shapes(self):
        for x, y in [(1, 1), ([1, 2], [1]), ([[1, 2]], [[1, 2]])]:
            with self.assertRaises(ValueError):
                stress_statistics(x, y)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        results, de = synthetic_results()
        self.table = subject_table(results, de, field='neg_amp', sign=-1)

    def test_cli_from_table_without_eeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'input.csv'
            self.table.to_csv(source, index=False)
            args = ['main.py', '--from-table', str(source), '--output-dir', str(root / 'output')]
            with patch.object(sys, 'argv', args), patch.object(experiment.cfg, 'DPI', 60), \
                    patch.object(experiment.cfg, 'FIELD', 'neg_amp'), \
                    patch.object(experiment, 'collect_subject_results') as load, \
                    contextlib.redirect_stdout(io.StringIO()):
                experiment.main()
            load.assert_not_called()
            folder = root / 'output' / experiment.transition_mode() / 'N145'
            means = pd.read_csv(folder / 'condition_means.csv')
            metrics = pd.read_csv(folder / 'metrics.csv')
            self.assertEqual(len(means), 40)
            self.assertEqual(len(metrics), 22)
            self.assertTrue((metrics.stress_status == 'ok').all())
            for column in experiment.cfg.DE_COLUMNS:
                row = metrics[(metrics.dE_column == column) & (metrics.scope == 'all')].iloc[0]
                self.assertEqual(row.n_points, 40)
                expected = paired_statistics(means[column], means.distance)
                self.assertAlmostEqual(row.stress, expected['stress'])
                self.assertGreater(row.pearson_r, .8)
                self.assertTrue((folder / f'stress_vs_{column}.png').is_file())
            metadata = json.loads((folder / 'settings.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['source'], str(source))
            self.assertEqual(metadata['amplitude_normalization'], 'as_in_input_table')

    def test_reject_wrong_orientation_and_duplicate_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            invalid = self.table.copy()
            invalid['distance'] *= -1
            with self.assertRaisesRegex(ValueError, 'Знак distance'):
                experiment.save_results(invalid, tmp)
            duplicated = pd.concat([self.table, self.table.iloc[[0]]])
            with self.assertRaisesRegex(ValueError, 'повтор'):
                experiment.save_results(duplicated, tmp)

    def test_negative_condition_does_not_block_group_output(self):
        mask = (self.table.center == 0) & (self.table.direction == '+a') & (self.table.nominal_dE == 3)
        self.table.loc[mask, 'amplitude'] = 1.
        self.table.loc[mask, 'distance'] = -1.
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment.cfg, 'DPI', 60), \
                contextlib.redirect_stdout(io.StringIO()):
            means, metrics = experiment.save_results(self.table, tmp)
            saved = pd.read_csv(Path(tmp) / 'metrics.csv')
        self.assertEqual(len(means), 40)
        for frame in (metrics, saved):
            group = frame[frame.scope == 'all']
            self.assertTrue(np.isfinite(group.stress).all())
            self.assertTrue((group.n_points == 40).all())
            self.assertTrue((group.n_negative_response == 1).all())
            self.assertTrue(np.isfinite(frame[frame.scope == 'center 0 +a'].stress).all())


if __name__ == '__main__':
    unittest.main()
