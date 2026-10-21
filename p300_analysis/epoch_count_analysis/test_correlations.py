"""Эквивалентность корреляций основному анализу и постоянство состава группы."""

import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats

from config import CONTRASTS, DIRECTIONS
from group_analysis import normalize_amplitudes, subject_contrast, subject_value
from epoch_count_analysis import correlations
from epoch_count_analysis.correlations import FIELDS, analyze_correlations, correlation_coefficients
from epoch_count_analysis.settings import Settings
from epoch_count_analysis.test_snr import synthetic_epochs
from peaks import detect_subject_peak_pair, extract_local_peak


def peak_records(repeats=5):
    rng = np.random.default_rng(812)
    records = []
    for person in range(3):
        record = {'center': 0, 'recording': f'person_{person}', 'contrasts': {},
                  'peak_samples': {}, 'available_epochs': {}}
        for d_index, direction in enumerate(DIRECTIONS):
            for c in CONTRASTS:
                key = direction, c
                record['available_epochs'][key] = 40
                record['contrasts'][key] = c * .5 + d_index * .13 + person * .02
                record['peak_samples'][key] = {}
                for n in (20, 40):
                    record['peak_samples'][key][n] = {
                        'amp': c * (person + 1) + rng.normal(0, 2, repeats),
                        'neg_amp': -c * (person + 1) + rng.normal(0, 2, repeats),
                        'lat': np.round(110 - c + rng.normal(0, 4, repeats)),
                        'neg_lat': np.round(180 - c * .2 + rng.normal(0, 4, repeats)),
                    }
        records.append(record)
    return records


class CorrelationTests(unittest.TestCase):
    def test_full_n_matches_main_peak_extraction_with_original_filter_scale(self):
        from epoch_count_analysis import analysis
        epochs = synthetic_epochs()
        weights = np.array([[3., 4., 0., 0., 0., 0.]])
        projected = np.einsum('c,nct->nt', weights[0], epochs.get_data())
        times = epochs.times * 1000
        sign, p100, negative = detect_subject_peak_pair(projected.mean(axis=0) * 1e6, times)
        override = {'p100': (80., 125.), 'neg': (145., 195.)}
        settings = Settings(n_values=(40,), repeats=3)
        contrasts = {(d, c): c * .5 for d in DIRECTIONS for c in CONTRASTS}
        with patch.object(analysis, 'fit_xdawn', return_value=(weights, weights)), patch.object(
                analysis, 'SUBJECT_COMPONENTS', {(0, 0): 1}), patch.object(
                correlations, 'SUBJECT_PEAK_WINDOW_OVERRIDES', {(0, 0): override}), contextlib.redirect_stdout(io.StringIO()):
            _, record = analysis.analyze(epochs, 0, 0, 'full', contrasts, settings)
        for (direction, nominal), cell in epochs.metadata.groupby(['direction', 'dE']):
            erp = projected[cell.index].mean(axis=0) * 1e6
            expected = (*extract_local_peak(erp, times, override['p100'], sign, +1, p100),
                        *extract_local_peak(erp, times, override['neg'], sign, -1, negative))
            for field, value in zip(FIELDS, expected):
                np.testing.assert_allclose(record['peak_samples'][(direction, nominal)][40][field],
                                           np.repeat(value, 3), atol=1e-12)

    def test_vectorized_statistics_match_scipy_with_ties_and_missing_pairs(self):
        x = np.array([[1, 2, 2, 4, 5], [1, 2, np.nan, 4, 5], [1, 2, 3, 4, 5],
                      [.1, .1, .1, .1, .1], [1, 2, np.nan, np.nan, np.nan]])
        y = np.array([[5, 2, 2, 3, 1], [2, np.nan, 9, 3, 8], [1, 1, 1, 1, 1],
                      [1, 2, 3, 4, 5], [1, 2, np.nan, np.nan, np.nan]])
        pearson, spearman, counts = correlation_coefficients(x, y)
        for i in (0, 1):
            valid = np.isfinite(x[i]) & np.isfinite(y[i])
            self.assertAlmostEqual(pearson[i], stats.linregress(x[i, valid], y[i, valid]).rvalue)
            self.assertAlmostEqual(spearman[i], stats.spearmanr(x[i, valid], y[i, valid]).statistic)
        self.assertTrue(np.isnan(pearson[2:]).all())
        self.assertTrue(np.isnan(spearman[2:]).all())
        np.testing.assert_equal(counts, [5, 3, 5, 5, 2])

    def test_main_points_normalization_and_pooled_directions_are_reproduced(self):
        records = peak_records()
        records[0]['peak_samples'][('+a', 3)][20]['amp'][0] = np.nan
        settings = Settings(n_values=(20, 40), repeats=5)
        for mode in ('subject', 'group', None):
            with self.subTest(mode=mode), patch.object(correlations, 'AMP_NORM', mode), contextlib.redirect_stdout(io.StringIO()):
                table = analyze_correlations(records, settings)
            for _, row in table.iterrows():
                expected_r, expected_rho = [], []
                direction = None if row.direction == 'all' else row.direction
                for repeat in range(settings.repeats):
                    people = []
                    for record in records:
                        person = {'label': record['recording'], 'contrast': record['contrasts']}
                        for field in FIELDS:
                            person[field] = {key: samples[int(row.n)][field][repeat]
                                             for key, samples in record['peak_samples'].items()}
                        people.append(person)
                    normalize_amplitudes(people, mode, verbose=False)
                    x, y = [], []
                    for person in people:
                        for c in CONTRASTS:
                            value = subject_value(person, row.field, direction, c)
                            if np.isnan(value):
                                continue
                            x.append(subject_contrast(person, row.field, direction, c))
                            y.append(value)
                    expected_r.append(stats.linregress(x, y).rvalue)
                    expected_rho.append(stats.spearmanr(x, y).statistic)
                for prefix, values in (('pearson', expected_r), ('spearman', expected_rho)):
                    np.testing.assert_allclose([row[f'{prefix}_q05'], row[f'{prefix}_median'], row[f'{prefix}_q95']],
                                               np.quantile(values, [.05, .5, .95]), atol=1e-14)
                self.assertEqual(row.n_subjects, 3)
                self.assertEqual(row.recordings, 'person_0;person_1;person_2')

    def test_shorter_condition_is_capped_without_removing_person_or_n(self):
        records = peak_records()
        records[0]['available_epochs'][('+a', 3)] = 30
        records[0]['peak_samples'][('+a', 3)][30] = records[0]['peak_samples'][('+a', 3)].pop(40)
        with contextlib.redirect_stdout(io.StringIO()):
            table = analyze_correlations(records, Settings(n_values=(20, 40), repeats=5))
        self.assertEqual(set(table.n), {20, 40})
        self.assertTrue((table.n_subjects == 3).all())
        capped = table[(table.n == 40) & (table.direction == '+a')]
        self.assertTrue((capped.used_epochs_min == 30).all())
        self.assertTrue((capped.used_epochs_max == 40).all())
        self.assertTrue((capped.total_epochs == 590).all())
        self.assertTrue((capped.capped_cells == 1).all())
        records[0]['available_epochs'][('+a', 3)] = 0
        with self.assertRaisesRegex(ValueError, 'Нет эпох'):
            analyze_correlations(records, Settings(n_values=(20, 40), repeats=5))

    def test_missing_peaks_are_not_replaced_by_zero(self):
        records = peak_records()
        for record in records:
            for samples in record['peak_samples'].values():
                for values in samples.values():
                    values['lat'][:] = np.nan
        with contextlib.redirect_stdout(io.StringIO()):
            table = analyze_correlations(records, Settings(n_values=(20,), repeats=5))
        missing = table[table.field == 'lat']
        self.assertTrue(missing.pearson_median.isna().all())
        self.assertTrue((missing.pearson_valid_repeats == 0).all())
        self.assertTrue((missing.point_count_max == 0).all())

    def test_person_with_140_epochs_is_kept_up_to_other_persons_200(self):
        records = peak_records()
        settings = Settings(n_values=(100, 140, 160, 180, 200, 220), repeats=5)
        for i, record in enumerate(records):
            for key, samples in record['peak_samples'].items():
                count = 140 if i == 0 else 200
                record['available_epochs'][key] = count
                template = samples[40]
                record['peak_samples'][key] = {min(n, count): template for n in settings.n_values}
        with contextlib.redirect_stdout(io.StringIO()):
            table = analyze_correlations(records, settings)
        self.assertEqual(set(table.n), {100, 140, 160, 180, 200})
        self.assertTrue((table.n_subjects == 3).all())
        last = table[(table.n == 200) & (table.direction == '+a')]
        self.assertTrue((last.used_epochs_min == 140).all())
        self.assertTrue((last.used_epochs_max == 200).all())
        self.assertTrue((last.total_epochs == (140 + 200 + 200) * 5).all())
        self.assertTrue((last.capped_cells == 5).all())

    def test_correlations_stop_at_maximum_even_between_requested_grid_points(self):
        records = peak_records()
        settings = Settings(n_values=(20, 40, 60), repeats=5)
        for record in records:
            for key, samples in record['peak_samples'].items():
                record['available_epochs'][key] = 30
                samples[30] = samples.pop(40)
        with contextlib.redirect_stdout(io.StringIO()):
            table = analyze_correlations(records, settings)
        self.assertEqual(set(table.n), {20, 30})
        self.assertTrue((table[table.n == 30].used_epochs_min == 30).all())


if __name__ == '__main__':
    unittest.main()
