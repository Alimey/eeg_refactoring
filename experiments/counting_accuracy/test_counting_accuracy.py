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

from counting_accuracy.analysis import analyze_answers
from counting_accuracy import main as app


class CountingTests(unittest.TestCase):
    def test_exact_fraction_and_error_magnitude(self):
        records = [dict(participant_answer=a, correct_answer=c)
                   for a, c in [(100, 100), (99, 100), (120, 100), (90, 100)]]
        table, summary = analyze_answers(records)
        self.assertEqual(summary['exact_accuracy'], .25)
        self.assertAlmostEqual(summary['trust_coefficient'], .9225)
        np.testing.assert_allclose(table.count_score, [1, .99, .8, .9])
        self.assertEqual(summary['n_correct'], 1)
        self.assertEqual(summary['n_incorrect'], 3)
        self.assertEqual(summary['mean_absolute_error'], 7.75)
        self.assertEqual(summary['mean_signed_error'], 2.25)
        self.assertEqual(summary['mean_absolute_relative_error_pct'], 7.75)
        self.assertEqual(table.error.tolist(), [0, -1, 20, -10])
        np.testing.assert_allclose(table.relative_error_pct, [0, -1, 20, -10])
        self.assertEqual(summary['mean_relative_error_pct'], 2.25)
        self.assertEqual(summary['median_relative_error_pct'], -.5)
        self.assertAlmostEqual(summary['p05_relative_error_pct'], -8.65)
        self.assertAlmostEqual(summary['p95_relative_error_pct'], 17)

    def test_symmetric_relative_penalty_and_clipping_before_averaging(self):
        table, summary = analyze_answers([
            dict(participant_answer=a, correct_answer=c)
            for a, c in [(99, 100), (101, 100), (90, 100), (110, 100), (45, 50),
                         (0, 100), (200, 100), (400, 100)]
        ])
        np.testing.assert_allclose(table.count_score, [.99, .99, .9, .9, .9, 0, 0, 0])
        self.assertAlmostEqual(summary['trust_coefficient'], 4.68 / 8)
        self.assertEqual(summary['exact_accuracy'], 0)
        self.assertEqual(table.iloc[-1].absolute_relative_error_pct, 300)
        self.assertEqual(table.iloc[-1].relative_error_pct, 300)
        _, mixed = analyze_answers([dict(participant_answer=100, correct_answer=100),
                                    dict(participant_answer=400, correct_answer=100)])
        self.assertEqual(mixed['trust_coefficient'], .5)

    def test_missing_answers_do_not_inflate_fraction(self):
        _, summary = analyze_answers([
            dict(participant_answer=10, correct_answer=10),
            dict(correct_answer=10),
            dict(participant_answer='ten', correct_answer=10),
            dict(participant_answer=10),
        ])
        self.assertAlmostEqual(summary['trust_coefficient'], 1 / 3)
        self.assertEqual(summary['n_invalid_participant'], 2)
        self.assertEqual(summary['n_invalid_correct'], 1)
        self.assertEqual(summary['n_valid_pairs'], 1)
        self.assertEqual(summary['status'], 'partial')

    def test_zero_counts_and_empty_data(self):
        _, summary = analyze_answers([dict(participant_answer=0, correct_answer=0),
                                      dict(participant_answer=3, correct_answer=0)])
        self.assertEqual(summary['trust_coefficient'], .5)
        self.assertEqual(summary['mean_absolute_error'], 1.5)
        self.assertEqual(summary['n_relative_errors'], 0)
        self.assertTrue(np.isnan(summary['mean_absolute_relative_error_pct']))
        _, empty = analyze_answers([])
        self.assertTrue(np.isnan(empty['trust_coefficient']))
        self.assertEqual(empty['n_scored'], 0)

    def test_invalid_counts_and_structure(self):
        for value in [-1, 1.5, True, '10', np.inf, np.nan]:
            _, summary = analyze_answers([dict(participant_answer=value, correct_answer=10)])
            self.assertEqual(summary['trust_coefficient'], 0)
            self.assertEqual(summary['n_invalid_participant'], 1)
        for records in [{}, [3]]:
            with self.assertRaises(ValueError):
                analyze_answers(records)

    def test_files_and_missing_recording_without_bdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'data' / 'center_0' / 'first'
            source.mkdir(parents=True)
            (source / 'answers.json').write_text(json.dumps([
                dict(time=1, participant_answer=12, correct_answer=12),
                dict(time=2, participant_answer=11, correct_answer=12),
            ]), encoding='utf-8-sig')
            with patch.object(app.config, 'DATA_FOLDERS_DICT', {0: ['first', 'missing']}), \
                    patch.object(app.cfg, 'DPI', 40), contextlib.redirect_stdout(io.StringIO()):
                summary, errors = app.run([(0, 0), (0, 1)], root / 'data', root / 'output')
            self.assertEqual(len(errors), 1)
            self.assertAlmostEqual(summary.iloc[0].trust_coefficient, 23 / 24)
            self.assertEqual(summary.iloc[0].exact_accuracy, .5)
            self.assertEqual(summary.iloc[0].trust_definition, 'mean_clipped_relative_accuracy_v1')
            self.assertTrue(np.isnan(summary.iloc[1].trust_coefficient))
            self.assertEqual(summary.iloc[1].status, 'input_error')
            saved = pd.read_csv(root / 'output' / 'summary.csv')
            self.assertEqual(len(saved), 2)
            self.assertTrue((root / 'output' / '0_center' / 'counting_accuracy.png').is_file())
            for recording in ['first', 'missing']:
                folder = root / 'output' / '0_center' / recording
                self.assertTrue({'summary.csv', 'answers.csv', 'counting_errors.png', 'error_distribution_pct.png'} <=
                                {p.name for p in folder.iterdir()})

    def test_percentage_uses_each_correct_count_and_keeps_sign(self):
        from counting_accuracy.plots import plot_error_distribution
        import matplotlib.pyplot as plt
        table, _ = analyze_answers([dict(participant_answer=90, correct_answer=100),
                                    dict(participant_answer=40, correct_answer=50),
                                    dict(participant_answer=110, correct_answer=100),
                                    dict(participant_answer=0, correct_answer=0),
                                    dict(correct_answer=100)])
        np.testing.assert_allclose(table.relative_error_pct, [-10, -20, 10, np.nan, np.nan])
        for records in [[dict(participant_answer=10, correct_answer=10)] * 4,
                        [dict(participant_answer=11, correct_answer=10)]]:
            points, _ = analyze_answers(records)
            fig = plot_error_distribution(points, 'test', 0)
            fig.canvas.draw()
            self.assertEqual(len(fig.axes[1].collections[0].get_offsets()), len(records))
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
