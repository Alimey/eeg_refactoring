"""Проверки усреднения N эпох и отношения мощности ответа к фону."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
from analysis_scope import result_directory
from epoch_count_analysis.analysis import METHOD, estimate_curve, sample_averages
from epoch_count_analysis.settings import Settings


def synthetic_epochs():
    rng = np.random.default_rng(73)
    sfreq = 250.
    times = np.arange(-50, 201) / sfreq
    shape = 3 * np.exp(-.5 * ((times - .1) / .012) ** 2) - 2 * np.exp(-.5 * ((times - .165) / .015) ** 2)
    channels = np.array([1., .8, .7, .5, .3, .1])
    data, metadata = [], []
    for direction in DIRECTIONS:
        for contrast in CONTRASTS:
            for _ in range(40):
                metadata.append({"direction": direction, "dE": contrast})
                signal = channels[:, None] * shape * (.8 + contrast / 15.)
                data.append((signal + rng.normal(0, 2, (6, len(times)))) * 1e-6)
    info = mne.create_info(["O1", "O2", "Oz", "P3", "P4", "Pz"], sfreq, "eeg")
    return mne.EpochsArray(np.asarray(data), info, tmin=-.2, baseline=(-.2, 0),
                           metadata=pd.DataFrame(metadata), verbose=False)


class SNRTests(unittest.TestCase):
    def test_snr_is_power_of_average_not_average_of_powers(self):
        times = np.array([-200., -100., 60., 100.])
        data = np.array([[-1., 1., a, -a] for a in (2., 4., 8.)])
        settings = Settings(n_values=(1, 3), signal_window_ms=(60., 100.), repeats=20)
        settings.validate()
        rows = estimate_curve(data, times, settings, np.random.default_rng(1))
        self.assertEqual([row["n"] for row in rows], [1, 3])
        expected = np.mean(data, axis=0)
        ratio = np.mean(expected[2:] ** 2) / np.mean(expected[:2] ** 2)
        self.assertAlmostEqual(rows[-1]["snr_linear_median"], ratio)
        self.assertAlmostEqual(rows[-1]["snr_db_median"], 10 * np.log10(ratio))
        self.assertNotAlmostEqual(ratio, np.mean(data[:, 2:] ** 2))
        self.assertEqual(rows, estimate_curve(data, times, settings, np.random.default_rng(1)))

    def test_known_signal_and_noise(self):
        rng = np.random.default_rng(24)
        times = np.linspace(-200, 210, 400)
        signals = rng.normal(0, 2, (300, len(times))) + (times >= 60)[None, :]
        settings = Settings(n_values=(100, 200), repeats=200)
        rows = estimate_curve(signals, times, settings, np.random.default_rng(1))
        for row in rows:
            expected = 10 * np.log10(1 + row["n"] / 4.)
            self.assertAlmostEqual(row["snr_db_median"], expected, delta=.5)

    def test_zero_background_is_not_replaced_by_small_number(self):
        times = np.array([-200., -100., 60., 100.])
        data = np.array([[0., 0., 2., -2.] for _ in range(3)])
        settings = Settings(n_values=(3,), signal_window_ms=(60., 100.), repeats=5)
        row = estimate_curve(data, times, settings, np.random.default_rng(1))[0]
        self.assertEqual(row["valid_noise_fraction"], 0.)
        self.assertTrue(np.isnan(row["snr_db_median"]))

    def test_curve_ends_at_available_maximum(self):
        times = np.linspace(-200, 210, 50)
        signals = np.random.default_rng(1).normal(size=(99, len(times)))
        settings = Settings(n_values=(1, 21, 100), repeats=5)
        rows = estimate_curve(signals, times, settings, np.random.default_rng(2))
        self.assertEqual([r["n"] for r in rows], [1, 21, 99])
        self.assertTrue(all(r["available_epochs"] == 99 for r in rows))
        self.assertEqual(rows[-1]['used_epochs'], 99)

    def test_capping_uses_all_available_epochs_without_resampling_them(self):
        signals = np.random.default_rng(17).normal(size=(147, 50))
        settings = Settings(n_values=(20, 140, 160, 200), repeats=5)
        means = dict(sample_averages(signals, settings.n_values, settings, np.random.default_rng(2)))
        expected = np.broadcast_to(signals.mean(axis=0), (5, 50))
        np.testing.assert_array_equal(means[160], expected)
        np.testing.assert_array_equal(means[200], expected)
        self.assertFalse(np.allclose(means[140], expected))

    def test_one_filter_two_files_per_person_and_reject_old_method(self):
        import epoch_count_analysis.analysis as analysis
        import epoch_count_analysis.main as app
        epochs = synthetic_epochs()
        contrasts = {(d, c): 1.41 * c ** .63 for d in DIRECTIONS for c in CONTRASTS}
        settings = Settings(n_values=(21, 40), repeats=10, dpi=70)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(app, "DATA_FOLDERS_DICT", {0: ["synthetic"], 1: ["synthetic"]}), patch.object(
                    app, "load_subject_contrasts", return_value=contrasts), patch.object(
                    app, "person_process", side_effect=lambda *a: epochs.copy()) as loader, patch.object(
                    analysis, "fit_xdawn", wraps=analysis.fit_xdawn) as fits, contextlib.redirect_stdout(io.StringIO()):
                summaries, errors = app.run([(0, 0), (1, 0)], root, settings)
                self.assertEqual(errors, [])
                self.assertEqual(fits.call_count, 2)
                self.assertEqual(loader.call_args.kwargs, {})
                for center, frame in enumerate(summaries):
                    folder = result_directory(root, int(center)) / "epoch_count" / "synthetic"
                    self.assertEqual({p.name for p in folder.iterdir()},
                                     {"summary.csv", "snr_by_direction.png", "component_selection.csv"})
                    self.assertEqual(set(frame.method), {METHOD})
                    self.assertEqual(set(frame.available_epochs), {40})
                with patch.object(app, "person_process", side_effect=AssertionError("BDF must not be read")):
                    _, errors = app.run([(0, 0), (1, 0)], root, settings, plots_only=True)
                    self.assertEqual(errors, [])
                    for center in (0, 1):
                        path = result_directory(root, int(center)) / "epoch_count" / "synthetic" / "summary.csv"
                        pd.read_csv(path).drop(columns="method").to_csv(path, index=False)
                    _, errors = app.run([(0, 0), (1, 0)], root, settings, plots_only=True)
                    self.assertEqual(len(errors), 2)
                    self.assertTrue(all("без --plots-only" in message for message in errors))
                self.assertEqual(fits.call_count, 2)


if __name__ == "__main__":
    unittest.main()
