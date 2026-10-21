"""Проверки оценки SNR и одного индивидуального графика на запись."""

import contextlib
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

import data_loading
from config import CONTRASTS, DIRECTIONS
from snr_analysis.analysis import estimate_curve
from snr_analysis.events import make_pairs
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
    def test_known_snr_and_three_db_loss_on_halving_n(self):
        rng = np.random.default_rng(24)
        signals = 1. + rng.normal(0, np.sqrt(2), (200, 300))
        settings = Settings(n_values=(100, 200), repeats=500)
        rows = estimate_curve(signals, settings, np.random.default_rng(1))
        self.assertAlmostEqual(rows[0]["snr_db_median"], 10 * np.log10(25), delta=.35)
        self.assertAlmostEqual(rows[1]["snr_db_median"] - rows[0]["snr_db_median"], 10 * np.log10(2), delta=.35)
        again = estimate_curve(signals, settings, np.random.default_rng(1))
        self.assertEqual(rows, again)

    def test_negative_signal_and_zero_noise_are_not_hidden(self):
        a = np.array([1., -1., 1., -1.])
        settings = Settings(n_values=(4,), repeats=10)
        row = estimate_curve(np.array([a, -a]), settings, np.random.default_rng(2))[0]
        self.assertEqual(row["snr_linear_median"], -1.)
        self.assertEqual(row["unresolved_fraction"], 1.)
        self.assertTrue(np.isnan(row["snr_db_median"]))
        row = estimate_curve(np.array([a, a]), settings, np.random.default_rng(2))[0]
        self.assertEqual(row["valid_noise_fraction"], 0.)
        self.assertTrue(np.isnan(row["snr_db_median"]))

    def test_only_requested_available_n_are_calculated(self):
        signals = np.random.default_rng(1).normal(size=(99, 50))
        settings = Settings(n_values=(20, 100, 200), repeats=5)
        rows = estimate_curve(signals, settings, np.random.default_rng(2))
        self.assertEqual([r["n"] for r in rows], [20, 100])
        self.assertTrue(all(r["available_epochs"] == 198 for r in rows))

    def test_one_xdawn_fit_and_two_files_per_recording(self):
        import snr_analysis.analysis as analysis
        import snr_analysis.main as app
        epochs, journal = synthetic_recording(20)
        contrasts = {(d, c): 1.41 * c ** .63 for d in DIRECTIONS for c in CONTRASTS}
        settings = Settings(n_values=(20, 40), repeats=10, dpi=70)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for center in (0, 1):
                source = root / "data" / f"center_{center}" / "synthetic"
                source.mkdir(parents=True)
                (source / "timestamps.json").write_text(json.dumps(journal))
            with patch.object(app, "BASE_DATA_DIR", root / "data"), patch.object(
                    app, "DATA_FOLDERS_DICT", {0: ["synthetic"], 1: ["synthetic"]}), patch.object(
                    app, "load_subject_contrasts", return_value=contrasts), patch.object(
                    app, "person_process", side_effect=lambda *a, **k: epochs.copy()), patch.object(
                    analysis, "fit_xdawn", wraps=analysis.fit_xdawn) as fits, contextlib.redirect_stdout(io.StringIO()):
                summaries, errors = app.run([(0, 0), (1, 0)], root / "results", settings)
                self.assertEqual(errors, [])
                self.assertEqual(fits.call_count, 2)
                for center in (0, 1):
                    folder = root / "results" / f"{center}_center" / "snr" / "synthetic"
                    self.assertEqual({p.name for p in folder.iterdir()}, {"summary.csv", "snr_by_direction.png"})
                # Старые таблицы тоже можно использовать без загрузки EEG.
                for center in (0, 1):
                    path = root / "results" / f"{center}_center" / "snr" / "synthetic" / "summary.csv"
                    frame = pd.read_csv(path)
                    frame["stage"], frame["sampling"], frame["noise_split"] = "fixed_filter", "random", "random_pairs"
                    frame.to_csv(path, index=False)
                with patch.object(app, "person_process", side_effect=AssertionError("BDF must not be read")):
                    _, errors = app.run([(0, 0), (1, 0)], root / "results", settings, plots_only=True)
                self.assertEqual(errors, [])
                self.assertEqual(fits.call_count, 2)
        self.assertEqual(len(summaries), 2)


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

if __name__ == "__main__":
    unittest.main()
