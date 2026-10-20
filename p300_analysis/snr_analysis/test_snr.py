"""Проверки известного SNR, отбора пар, временной изоляции и полного запуска."""

import contextlib
from dataclasses import replace
import gzip
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
import data_loading
from snr_analysis.analysis import (
    add_comparisons, analyze_curve, candidates, cross_validate, fit_model, sizes,
)
from snr_analysis.events import make_pairs, split_temporally
from snr_analysis.main import run
from snr_analysis.metrics import as_db, peak_template, split_snr
from snr_analysis.settings import Settings


def synthetic_recording(pairs_per_cell=12, directions=DIRECTIONS, contrasts=CONTRASTS):
    rng = np.random.default_rng(73)
    sfreq = 250.
    times = np.arange(-50, 201) / sfreq
    shape = 3 * np.exp(-.5 * ((times - .1) / .012) ** 2) - 2 * np.exp(-.5 * ((times - .165) / .015) ** 2)
    channels = np.array([1., .8, .7, .5, .3, .1])
    data, events, metadata, journal = [], [], [], []
    current = 1.
    for direction in directions:
        for contrast in contrasts:
            for _ in range(pairs_per_cell):
                for kind in ("Reference", "Test"):
                    index = len(journal)
                    journal.append({"type": kind, "timestamp": current * 1000,
                                    "direction": direction if kind == "Test" else None,
                                    "dE": contrast if kind == "Test" else 0, "block": 0})
                    metadata.append({"direction": direction, "dE": contrast,
                                     "eeg_time_ms": current * 1000, "json_index": index,
                                     "stimulus_type": kind})
                    signal = channels[:, None] * shape * (.8 + contrast / 15.)
                    data.append((signal + rng.normal(0, 2, (6, len(times)))) * 1e-6)
                    events.append([round(current * sfreq), 0, 1])
                    current += 1.2
    info = mne.create_info(["O1", "O2", "Oz", "P3", "P4", "Pz"], sfreq, "eeg")
    epochs = mne.EpochsArray(np.asarray(data), info, events=np.asarray(events), tmin=-.2,
                             baseline=(-.2, 0), metadata=pd.DataFrame(metadata), verbose=False)
    return epochs, journal


class SNRTests(unittest.TestCase):
    def test_known_noise_power_and_three_db_loss_on_halving_n(self):
        rng = np.random.default_rng(24)
        estimates = {}
        for n in (100, 200):
            noise, signal, ratios = [], [], []
            for _ in range(250):
                epochs = 1. + rng.normal(0, 2, (n, 300))
                row = split_snr(epochs[:n // 2].mean(axis=0), epochs[n // 2:].mean(axis=0), np.ones(300, bool))
                noise.append(row["noise_power"])
                signal.append(row["signal_power"])
                ratios.append(row["snr_linear"])
            self.assertAlmostEqual(np.mean(noise), 4. / n, delta=.002)
            self.assertAlmostEqual(np.mean(signal), 1., delta=.015)
            estimates[n] = as_db(np.median(ratios))
        self.assertAlmostEqual(estimates[200] - estimates[100], 10 * np.log10(2), delta=.3)

    def test_negative_signal_is_preserved(self):
        a = np.array([1., -1., 1., -1.])
        row = split_snr(a, -a, np.ones(4, bool))
        self.assertEqual(row["snr_linear"], -1.)
        self.assertEqual(row["unresolved"], 1)
        self.assertTrue(np.isnan(row["snr_db"]))
        row = split_snr(a, a, np.ones(4, bool))
        self.assertTrue(np.isnan(row["snr_linear"]))
        self.assertEqual(row["unresolved"], 1)

    def test_pairing_rejects_dropped_members_and_duplicate_json_matches(self):
        epochs, journal = synthetic_recording(6, ["+a"], [3])
        pairs, audit = make_pairs(epochs, journal)
        self.assertEqual(len(pairs), 6)
        self.assertTrue((audit.status == "paired").all())
        reduced = epochs[np.arange(1, len(epochs))]
        pairs, audit = make_pairs(reduced, journal)
        self.assertEqual(len(pairs), 5)
        self.assertEqual((audit.status == "unpaired").sum(), 1)
        epochs.metadata.loc[epochs.metadata.index[2], "json_index"] = 0
        pairs, audit = make_pairs(epochs, journal)
        self.assertEqual((audit.status == "duplicate_json_match").sum(), 2)
        self.assertEqual(len(pairs), 4)

    def test_temporal_splits_are_disjoint_with_full_epoch_guard(self):
        epochs, journal = synthetic_recording(16, ["+a", "-a"], [3])
        pairs, _ = make_pairs(epochs, journal)
        for _, train, test in split_temporally(pairs, epochs.tmin, epochs.tmax, 5.):
            self.assertTrue(set(train.pair_id).isdisjoint(test.pair_id))
            self.assertFalse(train.empty)
            for _, a in train.iterrows():
                for _, b in test.iterrows():
                    gap = max((b.start_ms - a.end_ms) / 1000. + epochs.tmin - epochs.tmax,
                              (a.start_ms - b.end_ms) / 1000. + epochs.tmin - epochs.tmax)
                    self.assertGreater(gap, 5.)

    def test_nested_sampling_and_reproducible_indices(self):
        epochs, journal = synthetic_recording(8, ["+a"], [3])
        pairs, _ = make_pairs(epochs, journal)
        signals = epochs.get_data().mean(axis=1).reshape(8, 2, -1).mean(axis=1) * 1e6
        times = epochs.times * 1000
        template = peak_template(signals.mean(axis=0), times)
        context = {"center": 0, "recording": "test", "stage": "fixed_filter", "fold": "full",
                   "model_repeat": 0, "train_n": 0, "training_epochs_total": 16, "component": 1,
                   "direction": "+a", "dE_nominal": 3., "dE": 2.8, "reference_epochs": 16}
        settings = Settings(n_values=(4, 8, 16), repeats=3)
        captures = []
        for _ in range(2):
            capture = []
            summary, _ = analyze_curve(signals, pairs, times, template, signals.mean(axis=0), template,
                                       context, settings, 3, ("test",),
                                       lambda row, a, b: capture.append((dict(row), tuple(a), tuple(b))),
                                       ("random", "first"))
            self.assertTrue(summary)
            captures.append(capture)
        for a, b in zip(*captures):
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(a[0]["snr_linear"], b[0]["snr_linear"])
        for repeat in range(3):
            rows = [r for r in captures[0] if r[0]["sampling"] == "random" and r[0]["repeat"] == repeat]
            previous = set()
            for row, a, b in rows:
                self.assertTrue(set(a).isdisjoint(b))
                self.assertEqual(len(a), len(b))
                current = set(a) | set(b)
                self.assertEqual(2 * len(current), row["n"])
                self.assertTrue(previous.issubset(current))
                previous = current
        self.assertEqual(sizes(9, (20, 40, 200)), [16])

    def test_no_recommendation_from_fixed_filter_or_missing_cv_coverage(self):
        rows = []
        for sampling in ("random", "first", "last"):
            for n in (20, 40):
                rows.append({"center": 0, "recording": "test", "stage": "fixed_filter", "fold": "full",
                             "model_repeat": 0, "train_n": 0, "direction": "+a", "dE_nominal": 3., "dE": 2.8,
                             "n": n, "sampling": sampling, "noise_split": "random_pairs",
                             "snr_db_median": 12., "both_peak_rate": 1., "valid_noise_fraction": 1.,
                             "unresolved_fraction": 0., "p_latency_error_abs_median": 0.,
                             "n_latency_error_abs_median": 0., "p_latency_error_valid_fraction": 1.,
                             "n_latency_error_valid_fraction": 1.})
        settings = Settings(cv_model_repeats=1)
        summary = add_comparisons(pd.DataFrame(rows), settings)
        result = candidates(summary, settings).iloc[0]
        self.assertEqual(result.fixed_filter_candidate_n, 20)
        self.assertEqual(result.status, "no_validated_candidate")
        self.assertTrue(np.isnan(result.held_out_candidate_usable_epochs))
        held = summary.iloc[:2].copy()
        held["stage"], held["fold"], held["train_n"] = "held_out", "early_to_late", 20
        result = candidates(pd.concat([summary, held]), settings).iloc[0]
        self.assertTrue(np.isnan(result.held_out_candidate_usable_epochs))

    def test_optional_metadata_does_not_change_original_preprocessing(self):
        info = mne.create_info(["O1", "O2"], 500, "eeg")
        raw = mne.io.RawArray(np.zeros((2, 10000)), info, verbose=False)
        onsets = .5 + np.arange(8) * 1.2
        raw.set_annotations(mne.Annotations(onsets, np.zeros(8), ["trigger"] * 8))
        journal = [{"type": "Reference" if i % 2 == 0 else "Test", "timestamp": t * 1000 + 10000,
                    "direction": None if i % 2 == 0 else "+a", "dE": 0 if i % 2 == 0 else 3}
                   for i, t in enumerate(onsets)]
        journal[4:4] = [{"type": "input_start", "timestamp": onsets[4] * 1000 + 9900},
                        {"type": "input_end", "timestamp": onsets[4] * 1000 + 9950}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "center_0" / "test"
            path.mkdir(parents=True)
            (path / "timestamps.json").write_text(json.dumps(journal))
            with patch.object(data_loading, "BASE_DATA_DIR", Path(directory)), patch.object(
                    mne.io, "read_raw_bdf", side_effect=lambda *a, **k: raw.copy()), contextlib.redirect_stdout(io.StringIO()):
                original = data_loading.person_process(0, "test")
                detailed = data_loading.person_process(0, "test", include_event_details=True)
        np.testing.assert_array_equal(original.get_data(), detailed.get_data())
        np.testing.assert_array_equal(original.events, detailed.events)
        np.testing.assert_array_equal(original.selection, detailed.selection)
        pd.testing.assert_frame_equal(original.metadata, detailed.metadata[original.metadata.columns])
        self.assertEqual(detailed.metadata.json_index.tolist(), [0, 1, 2, 3, 7, 8, 9])
        pairs, _ = make_pairs(detailed, journal)
        self.assertEqual(len(pairs), 3)

    def test_failed_largest_training_model_is_not_replaced_by_smaller_model(self):
        epochs, journal = synthetic_recording(12)
        pairs, _ = make_pairs(epochs, journal)
        report = []
        settings = Settings(n_values=(4, 8), cv_model_repeats=2, cv_guard_seconds=.2)
        with patch("snr_analysis.analysis.fit_model", side_effect=RuntimeError("failed")) as fit, contextlib.redirect_stdout(io.StringIO()):
            rows = cross_validate(epochs, pairs, {}, {"center": 0, "recording": "test"}, settings,
                                  lambda *a: self.fail("Не должно быть проверки без эталонной модели"), report)
        self.assertEqual(rows, [])
        self.assertEqual(fit.call_count, 4)
        self.assertTrue(all(r["train_n"] == 8 and r["status"] == "failed" for r in report))

    def unequal_maxima_summary(self):
        rows = []
        for recording, points in (("A", [(20, 1.), (40, 4.), (196, 100.)]),
                                   ("B", [(20, 9.), (40, 16.), (200, .1), (216, 80.)])):
            for n, value in points:
                rows.append({"center": 0, "recording": recording, "direction": "+a",
                             "dE_nominal": 3., "dE": 2.8, "n": n, "stage": "fixed_filter",
                             "sampling": "random", "noise_split": "random_pairs",
                             "snr_linear_median": value, "snr_db_median": as_db(value),
                             "unresolved_fraction": 0.})
        return pd.DataFrame(rows)

    def test_group_curve_never_connects_different_recording_sets(self):
        import matplotlib.pyplot as plt
        from snr_analysis.plots import plot_center
        frame = self.unequal_maxima_summary()
        original = frame.copy(deep=True)
        with tempfile.TemporaryDirectory() as directory, patch("snr_analysis.plots.save") as save:
            plot_center(frame, directory, Settings())
            figure = save.call_args.args[0]
            axis = figure.axes[0]
            group_line = next(line for line in axis.lines if line.get_linewidth() == 2.)
            np.testing.assert_equal(group_line.get_xdata(), [20, 40])
            np.testing.assert_allclose(group_line.get_ydata(), [as_db(5.), as_db(10.)])
            np.testing.assert_equal(axis.get_xticks(), [20, 40])
            for line in axis.lines:
                np.testing.assert_equal(line.get_xdata(), [20, 40])
            table = pd.read_csv(Path(directory) / "center_summary.csv")
            self.assertEqual(table.loc[table.included_in_group_curve, "n"].tolist(), [20, 40])
            self.assertTrue((table.expected_recordings == 2).all())
            plt.close(figure)
        pd.testing.assert_frame_equal(frame, original)

    def test_plots_only_reuses_saved_tables_without_loading_bdf(self):
        import snr_analysis.main as app
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "0_center" / "snr"
            folder.mkdir(parents=True)
            self.unequal_maxima_summary().to_csv(folder / "all_subjects_summary.csv", index=False)
            with patch.object(sys, "argv", ["snr", "--center", "0", "--plots-only", "--output-dir", directory]), patch.object(
                    app, "person_process", side_effect=AssertionError("BDF must not be loaded")), patch.object(
                    app, "run", side_effect=AssertionError("SNR must not be recalculated")), patch.object(
                    app, "plot_subject") as subject_plots, patch.object(app, "plot_center") as center_plot, contextlib.redirect_stdout(io.StringIO()):
                app.main()
            self.assertEqual(subject_plots.call_count, 2)
            self.assertEqual(center_plot.call_count, 1)

    def test_end_to_end_two_centers_with_real_xdawn_and_held_out_data(self):
        epochs, journal = synthetic_recording(12)
        contrasts = {(d, c): 1.41 * c ** .63 for d in DIRECTIONS for c in CONTRASTS}
        settings = Settings(n_values=(4, 8), repeats=2, cv_model_repeats=1,
                            cv_resamples=2, cv_guard_seconds=.2, dpi=70)
        import snr_analysis.main as main_module
        import snr_analysis.analysis as analysis_module
        fitted_ids = []

        def record_fit(training_epochs, *args, **kwargs):
            fitted_ids.append(set(training_epochs.metadata.json_index))
            return fit_model(training_epochs, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for center in (0, 1):
                source = root / "data" / f"center_{center}" / "synthetic"
                source.mkdir(parents=True)
                (source / "rec.bdf").touch()
                (source / "timestamps.json").write_text(json.dumps(journal))
            with patch.object(main_module, "BASE_DATA_DIR", root / "data"), patch.object(
                    main_module, "DATA_FOLDERS_DICT", {0: ["synthetic"], 1: ["synthetic"]}), patch.object(
                    main_module, "load_subject_contrasts", return_value=contrasts), patch.object(
                    main_module, "person_process", side_effect=lambda *a, **k: epochs.copy()), patch.object(
                    analysis_module, "fit_model", side_effect=record_fit) as fits, contextlib.redirect_stdout(io.StringIO()):
                summaries, errors = run([(0, 0), (1, 0)], root / "results", settings)
            self.assertEqual(errors, [])
            self.assertEqual(len(summaries), 2)
            self.assertGreater(fits.call_count, 4)
            for center, summary in enumerate(summaries):
                folder = root / "results" / f"{center}_center" / "snr" / "synthetic"
                metadata = json.loads((folder / "run_metadata.json").read_text())
                held = summary[summary.stage == "held_out"]
                self.assertFalse(held.empty)
                self.assertEqual(set(held.fold), {"early_to_late", "late_to_early"})
                for model in metadata["models"]:
                    if model.get("status") == "ok":
                        self.assertTrue(set(model["training_pair_ids"]).isdisjoint(model["testing_pair_ids"]))
                        expected_ids = {event for pair in model["training_pair_ids"] for event in (pair - 1, pair)}
                        self.assertIn(expected_ids, fitted_ids)
                self.assertTrue((folder / "held_out_training.png").is_file())
                self.assertTrue((folder / "erp_examples.png").is_file())
                self.assertTrue((folder.parent / "center_snr.png").is_file())
                with gzip.open(folder / "repetitions.csv.gz", "rt") as stream:
                    raw = pd.read_csv(stream)
                self.assertIn("half_a_pair_ids", raw.columns)
                self.assertTrue((raw.n % 4 == 0).all())
                self.assertTrue((raw.training_epochs_total[raw.stage == "held_out"]
                                 == 20 * raw.train_n[raw.stage == "held_out"]).all())
                for _, group in raw[raw.stage == "held_out"].groupby(
                        ["fold", "direction", "dE_nominal", "n", "sampling", "repeat", "noise_split"]):
                    self.assertEqual(group.half_a_pair_ids.nunique(), 1)
                    self.assertEqual(group.half_b_pair_ids.nunique(), 1)
            self.assertFalse((root / "results" / "combined_centers").exists())


if __name__ == "__main__":
    unittest.main()
