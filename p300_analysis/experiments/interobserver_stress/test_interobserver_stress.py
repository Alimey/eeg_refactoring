import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from epoch_count_analysis.settings import Settings
from epoch_count_analysis.test_correlations import peak_records
from interobserver_stress.analysis import analyze_center
from interobserver_stress.metrics import amplitude_stress, leave_one_out, normalize_responses
from stress_time_analysis.analysis import KEYS


def prepared_records(repeats=4):
    records = peak_records(repeats=repeats)
    for i, record in enumerate(records):
        record['timing'] = {key: dict(seconds_per_epoch=2. + .1 * i) for key in KEYS}
    return records


class MetricTests(unittest.TestCase):
    def test_identical_and_scaled_vectors_have_zero_stress(self):
        x = np.array([-1., 2., 3., 5.])
        for y, scale in ((x, 1.), (2 * x, .5), (-2 * x, -.5)):
            result = amplitude_stress(x, y)
            self.assertAlmostEqual(result['stress'], 0)
            self.assertAlmostEqual(result['stress_scale'], scale)
        self.assertEqual(amplitude_stress(x, -2 * x)['stress_status'], 'negative_scale')

    def test_formula_matches_direct_calculation(self):
        person = np.array([1., -2., 4., 5.])
        reference = np.array([2., 1., 3., 8.])
        factor = np.sum(person ** 2) / np.sum(person * reference)
        expected = 100 * np.linalg.norm(person - factor * reference) / np.linalg.norm(factor * reference)
        result = amplitude_stress(person, reference)
        self.assertAlmostEqual(result['stress'], expected)
        self.assertAlmostEqual(result['stress_scale'], factor)

    def test_leave_one_out_excludes_the_person(self):
        values = np.array([[1., 2., 3.], [1., 2., 3.], [10., 20., 30.]])
        table = leave_one_out(values)
        # Несмотря на разный масштаб, все три формы совпадают с эталоном остальных.
        np.testing.assert_allclose(table.stress, 0, atol=1e-12)
        self.assertTrue((table.n_reference_subjects == 2).all())
        changed = values.copy()
        changed[2] = [30, 1, 1]
        table = leave_one_out(changed)
        self.assertGreater(table.loc[2, 'stress'], 50)
        expected = amplitude_stress(changed[2], changed[:2].mean(axis=0))['stress']
        self.assertAlmostEqual(table.loc[2, 'stress'], expected)

    def test_common_finite_conditions_and_edge_cases(self):
        values = np.array([[1., 2., np.nan, 4.], [1., 2., 3., 4.], [1., 2., 3., 4.]])
        table = leave_one_out(values)
        self.assertTrue((table.n_points == 3).all())
        self.assertTrue(np.isfinite(table.stress).all())
        with self.assertRaisesRegex(ValueError, 'минимум два'):
            leave_one_out(values[:1])
        self.assertEqual(amplitude_stress([0, 0, 0], [1, 2, 3])['stress_status'], 'zero_vector')
        self.assertEqual(amplitude_stress([1, 0, 0], [0, 1, 0])['stress'], 100)

    def test_normalization_is_positive_and_does_not_flip_signs(self):
        values = np.array([[-1., 2.], [-3., 1.]])
        subject = normalize_responses(values, 'subject')
        np.testing.assert_allclose(np.mean(np.abs(subject), axis=1), 1)
        group = normalize_responses(values, 'group')
        self.assertAlmostEqual(np.mean(np.abs(group)), 1)
        np.testing.assert_array_equal(np.sign(subject), np.sign(values))
        np.testing.assert_allclose(normalize_responses(values, None), values)


class AnalysisTests(unittest.TestCase):
    def test_group_is_mean_of_every_person_not_pooled_vectors(self):
        records = prepared_records()
        settings = Settings(n_values=(20, 40), repeats=4)
        with contextlib.redirect_stdout(io.StringIO()):
            tables = analyze_center(records, settings, 'neg_amp', normalization='subject')
        individual, group = tables['individual_repeats'], tables['group_repeats']
        for (n, repeat), part in individual.groupby(['n', 'repeat']):
            row = group[(group.n == n) & (group.repeat == repeat)].iloc[0]
            self.assertAlmostEqual(row.stress, part.stress.mean())
            self.assertEqual(row.valid_subjects, 3)
            self.assertEqual(row.n_points, 20)
        self.assertEqual(set(group.n), {20, 40})
        self.assertEqual(len(tables['group_summary']), 2)
        self.assertEqual(len(tables['individual_summary']), 6)

    def test_time_axis_and_capping(self):
        records = prepared_records()
        settings = Settings(n_values=(100, 140, 180, 200), repeats=4)
        for i, record in enumerate(records):
            available = 140 if i == 0 else 190
            for key in KEYS:
                template = record['peak_samples'][key][40]
                record['available_epochs'][key] = available
                record['peak_samples'][key] = {min(n, available): template for n in settings.n_values}
        with contextlib.redirect_stdout(io.StringIO()):
            tables = analyze_center(records, settings, 'amp')
        self.assertEqual(set(tables['group_summary'].n), {100, 140, 180, 190})
        usage = tables['epoch_usage']
        final = usage[usage.n == 190]
        self.assertEqual(set(final.used_epochs), {140, 190})
        np.testing.assert_allclose(sorted(final.time_budget_s.unique()), [380., 399., 418.])
        np.testing.assert_allclose(sorted(final.used_equivalent_time_s.unique()), [280., 399., 418.])
        self.assertTrue(np.allclose(tables['group_summary'].time_per_pair_s,
                                    tables['group_summary'].n * 2.1))

    def test_failure_of_one_person_makes_group_repeat_missing(self):
        records = prepared_records()
        for key in KEYS:
            records[0]['peak_samples'][key][20]['amp'][0] = 0
        with contextlib.redirect_stdout(io.StringIO()):
            tables = analyze_center(records, Settings(n_values=(20,), repeats=4), 'amp', normalization=None)
        first = tables['group_repeats'].sort_values('repeat').iloc[0]
        self.assertTrue(np.isnan(first.stress))
        self.assertLess(first.valid_subjects, 3)
        self.assertEqual(tables['group_summary'].valid_repeats.iloc[0], 3)

    def test_requires_people_from_one_center_and_all_conditions(self):
        records = prepared_records()
        records[1]['center'] = 1
        with self.assertRaisesRegex(ValueError, 'одного центра'):
            analyze_center(records, Settings(repeats=4), 'amp')
        records[1]['center'] = 0
        records[0]['available_epochs'][KEYS[0]] = 0
        with self.assertRaisesRegex(ValueError, 'нет эпох'):
            analyze_center(records, Settings(repeats=4), 'amp')


if __name__ == '__main__':
    unittest.main()
