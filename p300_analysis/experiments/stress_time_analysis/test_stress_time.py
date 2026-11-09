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

from color_distance.analysis import subject_table, condition_means
from epoch_count_analysis.settings import Settings
from epoch_count_analysis.test_correlations import peak_records
from epoch_count_analysis.test_snr import synthetic_epochs
from group_analysis import normalize_amplitudes
from stress_analysis.metrics import stress_statistics
from stress_time_analysis import analysis, main as app
from stress_time_analysis.analysis import KEYS, analyze, prepare_record
from stress_time_analysis.timing import condition_timing

COLUMN = 'dE_CAM16_UCS_Huang2015'


def records_for_test():
    records = peak_records(repeats=3)
    for record in records:
        record['contrasts'] = {COLUMN: record['contrasts']}
        record['timing'] = {key: dict(cycle_s=2., seconds_per_epoch=2., timing_cycles=40) for key in KEYS}
    return records


class TimingTests(unittest.TestCase):
    def test_both_colors_and_pause_exclusion(self):
        events = [dict(type='Reference', actual_duration_ms=700),
                  dict(type='Test', direction='+a', dE=3, actual_duration_ms=1300),
                  dict(type='input_start', timestamp=2000), dict(type='input_end', timestamp=102000),
                  dict(type='Reference', actual_duration_ms=1100),
                  dict(type='Test', direction='+a', dE=3, actual_duration_ms=1300)]
        for mode, expected in [('to_test', 2.2), ('to_reference', 2.2), ('both', 1.1)]:
            result = condition_timing(events, [('+a', 3)], mode)[('+a', 3)]
            self.assertAlmostEqual(result['seconds_per_epoch'], expected)
            self.assertEqual(result['timing_cycles'], 2)
        events[-1].pop('actual_duration_ms')
        with self.assertRaisesRegex(ValueError, 'actual_duration_ms'):
            condition_timing(events, [('+a', 3)], 'to_test')

    def test_missing_condition_is_not_given_assumed_duration(self):
        with self.assertRaisesRegex(ValueError, 'Нет полных пар'):
            condition_timing([], [('+a', 3)], 'both')


class AnalysisTests(unittest.TestCase):
    def test_matches_existing_group_stress_in_each_repeat(self):
        records = records_for_test()
        for record in records:
            record['peak_samples'][('+a', 3)][20]['neg_amp'][:] = 1.
        settings = Settings(n_values=(20, 40), repeats=3)
        with contextlib.redirect_stdout(io.StringIO()):
            summary, samples, usage = analyze(records, settings, 'neg_amp', [COLUMN], normalization='subject')
        for n in (20, 40):
            for repeat in range(3):
                people, de = [], {}
                for record in records:
                    people.append(dict(center=0, label=record['recording'], **{
                        f: {k: record['peak_samples'][k][n][f][repeat] for k in KEYS} for f in ('amp', 'neg_amp')}))
                    de[0, record['recording']] = record['contrasts']
                normalize_amplitudes(people, 'subject', verbose=False)
                means = condition_means(subject_table(people, de, field='neg_amp', sign=-1), de_columns=(COLUMN,))
                expected = stress_statistics(means[COLUMN], means.distance)
                row = samples[(samples.scope == 'all') & (samples.n == n) & (samples.repeat == repeat)].iloc[0]
                self.assertAlmostEqual(row.stress, expected['stress'])
                self.assertEqual(row.time_per_pair_s, n * 2)
                self.assertEqual(row.n_points, 20)
        self.assertTrue((samples[(samples.scope == 'all') & (samples.n == 20)].n_negative_response == 1).all())
        self.assertTrue((usage.time_budget_s == usage.n * 2).all())
        self.assertEqual(len(summary), 12)

    def test_capped_participant_and_endpoint_between_grid_values(self):
        records = records_for_test()
        for i, record in enumerate(records):
            available = 140 if i == 0 else 190
            for key in KEYS:
                values = record['peak_samples'][key][40]
                record['available_epochs'][key] = available
                record['peak_samples'][key] = {min(n, available): values for n in (100, 140, 180, 190)}
        with contextlib.redirect_stdout(io.StringIO()):
            summary, _, usage = analyze(records, Settings(n_values=(100, 140, 180, 200), repeats=3), 'amp', [COLUMN])
        self.assertEqual(set(summary.n), {100, 140, 180, 190})
        final = usage[usage.n == 190]
        self.assertEqual(set(final.used_epochs), {140, 190})
        self.assertEqual(set(final.used_equivalent_time_s), {280., 380.})
        self.assertEqual(set(final.time_budget_s), {380.})
        records[0]['available_epochs'][KEYS[0]] = 0
        with self.assertRaisesRegex(ValueError, 'нет эпох'):
            analyze(records, Settings(repeats=3), 'amp', [COLUMN])

    def test_prepare_and_sampling_from_epochs(self):
        records = []
        template = records_for_test()[0]
        for index in range(2):
            epochs = synthetic_epochs()
            weights = np.array([[3., 4., 0., 0., 0., 0.]])
            with patch.object(analysis, 'fit_xdawn', return_value=(weights, weights)), \
                    patch.object(analysis, 'SUBJECT_COMPONENTS', {(0, index): 1}), \
                    contextlib.redirect_stdout(io.StringIO()):
                record = prepare_record(epochs, 0, index, f's{index}', template['contrasts'], template['timing'])
            records.append(record)
        with contextlib.redirect_stdout(io.StringIO()):
            summary, _, usage = analyze(records, Settings(n_values=(20, 40), repeats=3), 'neg_amp', [COLUMN])
        self.assertTrue(np.isfinite(summary.stress_median).all())
        self.assertTrue(np.allclose(summary[summary.n == 40].stress_q05, summary[summary.n == 40].stress_q95))
        self.assertEqual(set(usage.used_epochs), {20, 40})

    def test_time_is_per_condition_mean_not_sum_of_people(self):
        records = records_for_test()
        for i, record in enumerate(records):
            for timing in record['timing'].values():
                timing['seconds_per_epoch'] = i + 1
        with contextlib.redirect_stdout(io.StringIO()):
            summary, _, _ = analyze(records, Settings(n_values=(20,), repeats=3), 'amp', [COLUMN])
        self.assertTrue((summary.time_per_pair_s == 40).all())

    def test_two_centers_keep_separate_conditions(self):
        records = records_for_test()
        for i, record in enumerate(records):
            record['center'] = 0 if i == 0 else 1
            for timing in record['timing'].values():
                timing['seconds_per_epoch'] = i + 1
        with contextlib.redirect_stdout(io.StringIO()):
            summary, samples, _ = analyze(records, Settings(n_values=(20,), repeats=3), 'neg_amp', [COLUMN])
        overall = summary[summary.scope == 'all'].iloc[0]
        self.assertEqual(overall.point_count_min, 40)
        self.assertEqual(overall.n_subjects, 3)
        self.assertEqual(overall.time_per_pair_s, 35)
        self.assertEqual(summary[summary.scope == 'center 0'].time_per_pair_s.iloc[0], 20)
        self.assertEqual(summary[summary.scope == 'center 1'].time_per_pair_s.iloc[0], 50)
        self.assertTrue((samples[samples.scope == 'center 1 +a'].n_points == 5).all())

    def test_main_outputs_and_plots_only(self):
        records = records_for_test()[:2]
        for record in records:
            record['component_scores'] = pd.DataFrame({'component': [1]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for record in records:
                folder = root / 'data' / 'center_0' / record['recording']
                folder.mkdir(parents=True)
                events = [event for d, c in KEYS for event in
                          [dict(type='Reference', actual_duration_ms=900),
                           dict(type='Test', direction=d, dE=c, actual_duration_ms=1100)]]
                (folder / 'timestamps.json').write_text(json.dumps(events))
            with patch.object(app.config, 'BASE_DATA_DIR', root / 'data'), \
                    patch.object(app.config, 'DATA_FOLDERS_DICT', {0: [r['recording'] for r in records]}), \
                    patch.object(app.cfg, 'SETTINGS', Settings(n_values=(20, 40), repeats=3, dpi=45)), \
                    patch.object(app.cfg, 'DE_COLUMNS', (COLUMN,)), \
                    patch.object(app, 'load_subject_contrasts', return_value=records[0]['contrasts'][COLUMN]), \
                    patch.object(app, 'person_process') as load, \
                    patch.object(app, 'prepare_record', side_effect=records), contextlib.redirect_stdout(io.StringIO()):
                summary = app.run([(0, 0), (0, 1)], root / 'output')
                self.assertEqual(load.call_count, 2)
                app.save_plots(summary, root / 'output', app.cfg.FIELD, 45)
            all_folder = app.result_directory(root / 'output', 'all_centers') / app.PEAKS[app.cfg.FIELD]
            self.assertTrue({'stress_summary.csv', 'stress_repeats.csv', 'epoch_usage.csv', 'timing.csv', 'settings.json',
                             f'stress_time_{COLUMN}.png'} <= {p.name for p in all_folder.iterdir()})
            center_folder = app.result_directory(root / 'output', 0) / app.PEAKS[app.cfg.FIELD]
            self.assertTrue((center_folder / f'stress_time_{COLUMN}.png').is_file())


if __name__ == '__main__':
    unittest.main()
