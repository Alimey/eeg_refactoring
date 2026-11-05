"""Групповой ERP: равный вклад людей, неизменный состав и SNR после усреднения."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
from analysis_scope import result_directory
from epoch_count_analysis.group import analyze_group
from epoch_count_analysis.settings import Settings
from epoch_count_analysis.test_snr import synthetic_epochs


def two_records():
    records = []
    for name, count, waveform in (("A", 3, [-1., 1., 2., -2.]), ("B", 5, [.5, -.5, -4., 4.])):
        signal = np.tile(waveform, (count, 1))
        records.append({"center": 0, "recording": name, "times": np.array([-200., -100., 60., 100.]),
                        "signals": {("+a", 3): signal}, "contrasts": {("+a", 3): 2.8},
                        "mean_erp": signal.mean(axis=0)})
    return records


class GroupSNRTests(unittest.TestCase):
    def test_snr_of_group_erp_not_mean_of_individual_snr(self):
        settings = Settings(n_values=(1, 3, 5, 10), repeats=5, signal_window_ms=(60., 100.))
        with patch("epoch_count_analysis.group.detect_subject_peak_pair", side_effect=[(1., 100, 170), (-1., 100, 170)]), contextlib.redirect_stdout(io.StringIO()):
            summary = analyze_group(two_records(), settings)
        self.assertEqual(summary.n.tolist(), [1, 3, 5])
        self.assertEqual(summary.total_epochs.tolist(), [2, 6, 8])
        self.assertEqual(summary.used_epochs_min.tolist(), [1, 3, 3])
        self.assertEqual(summary.used_epochs_max.tolist(), [1, 3, 5])
        self.assertEqual(summary.capped_subjects.tolist(), [0, 0, 1])
        self.assertTrue((summary.n_subjects == 2).all())
        self.assertTrue((summary.recordings == "A;B").all())
        # Средний ERP: фон ±0.75, ответ ±3; отношение мощностей = 16.
        np.testing.assert_allclose(summary.snr_linear_median, [16., 16., 16.])
        self.assertNotAlmostEqual(summary.snr_linear_median.iloc[0], (4. + 64.) / 2)

    def test_missing_condition_never_removes_one_person_from_curve(self):
        records = two_records()
        records[1]["signals"] = {}
        with patch("epoch_count_analysis.group.detect_subject_peak_pair", return_value=(1., 100, 170)), contextlib.redirect_stdout(io.StringIO()):
            summary = analyze_group(records, Settings(n_values=(1,)))
        self.assertTrue(summary.empty)

    def test_incompatible_time_axes_and_mixed_centers_are_rejected(self):
        records = two_records()
        records[1]["center"] = 1
        with self.assertRaisesRegex(ValueError, "отдельно"):
            analyze_group(records, Settings())
        records[1]["center"] = 0
        records[1]["times"][-1] += 1
        with patch("epoch_count_analysis.group.detect_subject_peak_pair", return_value=(1., 100, 170)), self.assertRaisesRegex(ValueError, "временная сетка"):
            analyze_group(records, Settings())

    def test_filter_gain_does_not_change_persons_weight_in_group_erp(self):
        import epoch_count_analysis.analysis as analysis
        epochs = synthetic_epochs()
        contrasts = {(d, c): 2.8 for d in DIRECTIONS for c in CONTRASTS}
        settings = Settings(n_values=(40,), repeats=1)
        weights = np.zeros((1, 6))
        weights[0, 0] = 1.
        prepared = []
        for gain in (1., 13.):
            with patch.object(analysis, "fit_xdawn", return_value=(weights * gain, weights)), contextlib.redirect_stdout(io.StringIO()):
                _, record = analysis.analyze(epochs, 0, 0, "A", contrasts, settings)
                prepared.append(record)
        np.testing.assert_allclose(prepared[0]["mean_erp"], prepared[1]["mean_erp"])
        for key in prepared[0]["signals"]:
            np.testing.assert_allclose(prepared[0]["signals"][key], prepared[1]["signals"][key])

    def test_failed_person_prevents_group_computation_for_smaller_cohort(self):
        import epoch_count_analysis.main as app
        frame = pd.DataFrame({"n": [20]})
        records = two_records()
        with tempfile.TemporaryDirectory() as directory, patch.object(
                app, "DATA_FOLDERS_DICT", {0: ["A", "B", "C"]}), patch.object(
                app, "analyze_subject", side_effect=[(frame, records[0]), (frame, records[1]), FileNotFoundError("C")]), patch.object(
                app, "analyze_group", side_effect=AssertionError("Нельзя исключать человека из группы")), contextlib.redirect_stdout(io.StringIO()):
            _, errors = app.run([(0, 0), (0, 1), (0, 2)], directory)
        self.assertEqual(len(errors), 1)

    def test_end_to_end_group_uses_one_fit_per_person_and_replots_without_eeg(self):
        import epoch_count_analysis.analysis as analysis
        import epoch_count_analysis.main as app
        epochs = synthetic_epochs()
        shorter = epochs[np.arange(0, len(epochs), 2)]
        within_condition = epochs.metadata.groupby(['direction', 'dE']).cumcount()
        longer = epochs[np.flatnonzero((epochs.metadata.direction != '+a') | (within_condition < 25))]
        contrasts = {(d, c): 1.41 * c ** .63 for d in DIRECTIONS for c in CONTRASTS}
        settings = Settings(n_values=(20, 40), repeats=5, dpi=70)
        subjects = [(0, 0), (0, 1), (1, 0), (1, 1)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(app, "DATA_FOLDERS_DICT", {0: ["A", "B"], 1: ["C", "D"]}), patch.object(
                    app, "load_subject_contrasts", return_value=contrasts), patch.object(
                    app, "person_process", side_effect=lambda center, name:
                        shorter.copy() if name in ('A', 'C') else longer.copy()), patch.object(
                    analysis, "SUBJECT_COMPONENTS", {key: 1 for key in subjects}), patch.object(
                    analysis, "fit_xdawn", wraps=analysis.fit_xdawn) as fits, contextlib.redirect_stdout(io.StringIO()):
                _, errors = app.run(subjects, root, settings)
                self.assertEqual(errors, [])
                self.assertEqual(fits.call_count, 4)
                for center in (0, 1):
                    folder = result_directory(root, int(center)) / "epoch_count"
                    group = pd.read_csv(folder / "group_summary.csv")
                    self.assertEqual(set(group.n_subjects), {2})
                    np.testing.assert_equal(group.total_epochs.to_numpy(), group.n.to_numpy() + 20)
                    self.assertTrue((group.used_epochs_min == 20).all())
                    self.assertTrue((folder / "group_snr_by_direction.png").is_file())
                    correlations = pd.read_csv(folder / "correlations.csv")
                    self.assertEqual(set(correlations.n), {20, 25, 40})
                    self.assertEqual(correlations[correlations.direction == '+a'].n.max(), 25)
                    self.assertEqual(set(correlations.field), {'amp', 'neg_amp'})
                    self.assertEqual(set(correlations.direction), {*DIRECTIONS, 'all'})
                    self.assertTrue((correlations.n_subjects == 2).all())
                    self.assertTrue((correlations.point_count_max <= 10).all())
                    capped = correlations[correlations.n == 40]
                    self.assertTrue((capped.used_epochs_min == 20).all())
                    self.assertTrue((capped.used_epochs_max == 40).all())
                    usage = pd.read_csv(folder / 'epoch_usage.csv')
                    capped_usage = usage[(usage.n == 40) & usage.recording.isin(['A', 'C'])]
                    self.assertFalse(capped_usage.empty)
                    self.assertTrue((capped_usage.used_epochs == 20).all())
                    for field in ('amp', 'neg_amp'):
                        self.assertTrue((folder / f'correlation_{field}_by_epochs.png').is_file())
                        self.assertTrue((folder / f'correlation_loss_{field}_by_epochs.png').is_file())
                    losses = pd.read_csv(folder / 'correlation_losses.csv')
                    self.assertTrue((losses.reference_n == 200).all())
                    self.assertTrue((losses.loss_kind == 'relative_strength_loss').all())
                    self.assertTrue((losses.pearson_loss_status == 'missing_reference').all())
                with patch.object(app, "person_process", side_effect=AssertionError("BDF must not be read")):
                    _, errors = app.run(subjects, root, settings, plots_only=True)
                    self.assertEqual(errors, [])
                self.assertEqual(fits.call_count, 4)


if __name__ == "__main__":
    unittest.main()
