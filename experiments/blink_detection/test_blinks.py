from pathlib import Path
import sys
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from blink_detection.channels import find_channels, frontal_channels
from blink_detection.detection import detect_blinks, flag_epochs, frontal_signal
from blink_detection.plots import plot_overview
from blink_detection.viewer import flagged_onsets, next_start, render

SFREQ = 250.
BLINKS_S = np.array([5.3, 12.1, 20.7, 33.4, 47.9, 61.2, 75.55, 88.8, 101.0, 112.6])


def synthetic_raw(names=("Fp1-A1A2", "Fp2-A1A2", "Oz-A1A2", "O1-A1A2"), polarity=1.0):
    rng = np.random.default_rng(3)
    times = np.arange(int(120 * SFREQ)) / SFREQ
    signs = np.broadcast_to(polarity, (len(BLINKS_S),))
    blink = sum(sign * np.exp(-.5 * ((times - t) / .08) ** 2) for t, sign in zip(BLINKS_S, signs)) * 150
    data = rng.normal(0, 8, (len(names), len(times))) + 10 * np.sin(2 * np.pi * 10 * times)
    data[:2] += blink
    data[2:] += blink * .05
    info = mne.create_info(list(names), SFREQ, "eeg")
    return mne.io.RawArray(data * 1e-6, info, verbose=False)


class BlinkTests(unittest.TestCase):
    def test_channels(self):
        self.assertEqual(find_channels(["Fp1-A1A2", "oz"], ("Oz", "Fp1")), ["oz", "Fp1-A1A2"])
        self.assertEqual(set(frontal_channels(["F3", "F4", "O1", "Pz"], ("Fp1",))), {"F3", "F4"})
        with self.assertRaisesRegex(ValueError, "FRONTAL_CHANNELS"):
            frontal_channels(["X1", "X2"], ("Fp1",))

    def test_detects_blinks_of_both_polarities(self):
        for polarity in (1.0, -1.0):
            raw = synthetic_raw(polarity=polarity)
            signal, names, _ = frontal_signal(raw)
            self.assertEqual(names, ["Fp1-A1A2", "Fp2-A1A2"])
            detection = detect_blinks(signal, SFREQ, polarity="auto")
            self.assertEqual(detection["polarity"], polarity)
            found = detection["samples"] / SFREQ
            self.assertEqual(len(found), len(BLINKS_S))
            np.testing.assert_allclose(found, BLINKS_S, atol=0.02)
            self.assertTrue((detection["amplitudes_uv"] > 100).all())

    def test_epoch_flags(self):
        raw = synthetic_raw()
        signal, _, _ = frontal_signal(raw)
        detection = detect_blinks(signal, SFREQ)
        onsets = np.arange(1.0, 118.0, 1.0) * 1000
        flags = flag_epochs(onsets, detection["samples"] / SFREQ * 1000, detection["filtered"], SFREQ)
        expected_analysis = np.array([any(o / 1000 - .4 <= b <= o / 1000 + .5 for b in BLINKS_S) for o in onsets])
        np.testing.assert_array_equal(flags.blink_analysis_window.to_numpy(), expected_analysis)
        self.assertTrue((flags.blink_epoch >= flags.blink_analysis_window).all())
        # Пик моргания внутри самой эпохи −200…800 мс даёт большой размах.
        inside = np.array([any(o / 1000 - .2 <= b <= o / 1000 + .8 for b in BLINKS_S) for o in onsets])
        self.assertTrue(flags.loc[inside, "ptp_over_threshold"].all())
        self.assertFalse(flags.loc[~flags.blink_epoch, "ptp_over_threshold"].any())

    def test_viewer_and_overview(self):
        raw = synthetic_raw()
        signal, _, _ = frontal_signal(raw)
        detection = detect_blinks(signal, SFREQ)
        detection["band"] = "1–10"
        onsets = np.arange(1.0, 118.0, 1.0) * 1000
        flags = flag_epochs(onsets, detection["samples"] / SFREQ * 1000, detection["filtered"], SFREQ)
        epochs = pd.concat([pd.DataFrame(dict(eeg_time_ms=onsets, direction="+a", dE=3,
                                              transition="to_test")), flags], axis=1)
        blinks = pd.DataFrame(dict(time_s=detection["samples"] / SFREQ))
        fig, ax = plt.subplots()
        render(ax, raw, ["Fp1-A1A2", "Oz-A1A2"], 0.0, 10.0, epochs, blinks, "synthetic")
        self.assertEqual(len(ax.lines) - 10, 2)  # 10 вертикальных линий эпох + 2 канала
        render(ax, raw, ["Fp1-A1A2", "Oz-A1A2"], 0.0, 10.0, epochs, blinks, "synthetic", band=None)
        self.assertIn("без фильтра", ax.get_title(loc="left"))
        plt.close(fig)
        flagged = flagged_onsets(epochs, 0.0)
        self.assertTrue(len(flagged))
        start = next_start(0.0, "blink", +1, flagged, 10.0, 120.0)
        self.assertAlmostEqual(start + 5.0, flagged[flagged > 5.0][0])
        self.assertEqual(next_start(0.0, "window", -1, flagged, 10.0, 120.0), 0.0)
        self.assertEqual(next_start(0.0, "window", +1, flagged, 10.0, 120.0), 10.0)
        plt.close(plot_overview("synthetic", detection, SFREQ, epochs))


    def test_analyze_recording_outputs(self):
        import blink_detection.main as app
        signs = np.tile([1, -1], 5)
        onsets = np.arange(1.0, 118.0, 1.0) * 1000
        metadata = pd.DataFrame(dict(eeg_time_ms=onsets, direction=np.tile(["+a", "-a", "+b", "-b"], 30)[:len(onsets)],
                                     dE=3, transition="to_test"))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(app, "epoch_metadata", return_value=metadata), \
                patch.object(app.mne.io, "read_raw_bdf", return_value=synthetic_raw(polarity=signs)), \
                patch.object(app.cfg, "SNIPPET_MAX", 3), \
                patch.object(mne.io.BaseRaw, "plot", side_effect=AssertionError("Не открывать ленту")), \
                patch.object(plt, "show", side_effect=AssertionError("Не открывать окно")), \
                contextlib.redirect_stdout(io.StringIO()):
            summary = app.analyze_recording(0, "synthetic", tmp)
            folder = next(Path(tmp).rglob("synthetic"))
            files = {p.name for p in folder.iterdir()}
            blinks = pd.read_csv(folder / "blinks.csv", dtype={"epochs_analysis_window": str, "epochs_any_part": str})
            flagged = pd.read_csv(folder / "blink_epochs.csv")
            epochs = pd.read_csv(folder / "epochs.csv")
            snippets = sorted((folder / "blink_snippets").glob("blink_*.png"))
        self.assertEqual(summary["blinks"], len(BLINKS_S))
        self.assertEqual(summary["polarity"], "both")
        self.assertEqual(summary["blinks_positive"], 5)
        self.assertEqual(summary["blinks_negative"], 5)
        self.assertEqual(summary["epochs"], len(onsets))
        self.assertGreater(summary["epochs_blink_analysis_window"], 0)
        self.assertTrue({"epochs.csv", "blinks.csv", "blink_overview.png",
                         "blink_epochs_by_condition.csv"} <= files)
        np.testing.assert_allclose(blinks.time_s, BLINKS_S, atol=0.02)
        self.assertTrue((blinks.amplitude_uv > 100).all())
        np.testing.assert_array_equal(blinks.polarity, signs)
        np.testing.assert_allclose(blinks.signed_amplitude_uv, blinks.amplitude_uv * signs)
        self.assertEqual(len(snippets), 3)
        self.assertEqual(summary["snippets_saved"], 3)
        self.assertTrue(snippets[0].name.startswith("blink_0001_"))
        self.assertTrue(snippets[-1].name.startswith("blink_0010_"))
        self.assertEqual(list(epochs.epoch_number), list(range(1, len(onsets) + 1)))
        # Номера эпох у морганий совпадают с флагами эпох.
        from_blinks = {int(n) for ids in blinks.epochs_analysis_window.dropna() for n in str(ids).split(";")}
        self.assertEqual(from_blinks, set(epochs.epoch_number[epochs.blink_analysis_window]))
        self.assertEqual(set(flagged.epoch_number), set(epochs.epoch_number[epochs.blink_epoch]))

    def test_snippet_limit_replaces_old_frames_and_handles_legacy_none(self):
        from blink_detection import tape
        blinks = pd.DataFrame(dict(blink=np.arange(1, 42), time_s=np.arange(1., 42.),
                                   amplitude_uv=150., epochs_analysis_window=""))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(tape, "render"), \
                patch.object(tape.Figure, "savefig", autospec=True,
                             side_effect=lambda fig, path, **kwargs: Path(path).touch()), \
                contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            raw = synthetic_raw()
            (folder / 'notes.txt').write_text('keep', encoding='utf-8')
            for limit, expected in [(None, 30), (2, 2), (1, 1), (0, 0)]:
                with patch.object(tape.cfg, "SNIPPET_MAX", limit):
                    self.assertEqual(tape.save_snippets(raw, blinks, pd.DataFrame(), folder, 'test'), expected)
                files = sorted(folder.glob('blink_*.png'))
                self.assertEqual(len(files), expected)
                if expected > 1:
                    self.assertTrue(files[0].name.startswith('blink_0001_'))
                    self.assertTrue(files[-1].name.startswith('blink_0041_'))
                self.assertTrue((folder / 'notes.txt').exists())
            with patch.object(tape.cfg, "SNIPPET_MAX", 30):
                self.assertEqual(tape.save_snippets(raw, blinks.iloc[:0], pd.DataFrame(), folder, 'test'), 0)
            with patch.object(tape.cfg, "SNIPPET_MAX", -1):
                with self.assertRaisesRegex(ValueError, 'SNIPPET_MAX'):
                    tape.save_snippets(raw, blinks, pd.DataFrame(), folder, 'test')

    def test_batch_continues_without_windows_with_legacy_settings(self):
        import blink_detection.main as app
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(sys, "argv", ['main.py', '--output-dir', tmp]), \
                patch.object(app.cfg, "OPEN_TAPE", True, create=True), \
                patch.object(app, "configure_experiment", return_value=[(0, 0), (0, 1)]), \
                patch.object(app, "analyze_recording", return_value={'center': 0}) as analyze, \
                patch.object(plt, "show", side_effect=AssertionError("Не открывать окно")), \
                contextlib.redirect_stdout(io.StringIO()):
            app.result_directory(tmp, 0).mkdir(parents=True, exist_ok=True)
            app.main()
            self.assertEqual(analyze.call_count, 2)
            self.assertEqual([call.args[1] for call in analyze.call_args_list], app.DATA_FOLDERS_DICT[0][:2])

    def test_tape_annotations(self):
        from blink_detection.tape import tape_annotations
        blinks = pd.DataFrame(dict(time_s=[5.3, 12.1]))
        epochs = pd.DataFrame(dict(eeg_time_ms=[5000., 9000.], transition=["to_test", "to_reference"],
                                   blink_analysis_window=[True, False]))
        notes = tape_annotations(blinks, epochs, 0.0)
        pairs = sorted(zip(np.round(notes.onset, 3), notes.description))
        self.assertEqual(pairs, [(5.0, "Reference→Test (blink)"), (5.1, "blink"),
                                 (9.0, "Test→Reference"), (11.9, "blink")])


    def test_bad_frontal_channel_is_excluded(self):
        raw = synthetic_raw(names=("Fp1", "Fp2", "Fpz", "O1"))
        data = raw.get_data()
        data[2] = 0.0                                   # Fpz не подключён
        flat = mne.io.RawArray(data, raw.info, verbose=False)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            signal, names, excluded = frontal_signal(flat)
        self.assertEqual(names, ["Fp1", "Fp2"])
        self.assertIn("Fpz", excluded)
        self.assertIn("плоский", output.getvalue())
        rng = np.random.default_rng(1)
        data[2] = np.cumsum(rng.normal(0, 30, data.shape[1])) * 1e-6 + rng.normal(0, 200, data.shape[1]) * 1e-6
        noisy = mne.io.RawArray(data, raw.info, verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            _, names, excluded = frontal_signal(noisy)
        self.assertEqual(names, ["Fp1", "Fp2"])
        self.assertEqual(len(detect_blinks(frontal_signal(noisy)[0], SFREQ)["samples"]), len(BLINKS_S))


    def test_fixed_polarity_ignores_troughs(self):
        # Отрицательные волны при знаке +1 морганиями не считаются.
        raw = synthetic_raw(polarity=-1.0)
        signal, _, _ = frontal_signal(raw)
        self.assertEqual(len(detect_blinks(signal, SFREQ, polarity=1.0)["samples"]), 0)
        self.assertEqual(len(detect_blinks(signal, SFREQ, polarity=-1.0)["samples"]), len(BLINKS_S))

    def test_both_finds_mixed_polarities_in_one_recording(self):
        signs = np.tile([1, -1], 5)
        signal, _, _ = frontal_signal(synthetic_raw(polarity=signs))
        detection = detect_blinks(signal, SFREQ, polarity="both")
        np.testing.assert_allclose(detection["samples"] / SFREQ, BLINKS_S, atol=.02)
        np.testing.assert_array_equal(detection["polarities"], signs)
        self.assertEqual(set(detection["thresholds_uv"]), {1, -1})

    def test_opposite_close_peaks_keep_only_larger_amplitude(self):
        times = np.arange(int(5 * SFREQ)) / SFREQ
        signal = (100 * np.exp(-.5 * ((times - 1) / .035) ** 2)
                  - 120 * np.exp(-.5 * ((times - 1.16) / .035) ** 2)
                  + 90 * np.exp(-.5 * ((times - 3) / .035) ** 2))
        with patch("blink_detection.detection.mne.filter.filter_data", return_value=signal):
            detection = detect_blinks(signal, SFREQ, polarity="both")
        np.testing.assert_allclose(detection["samples"] / SFREQ, [1.16, 3], atol=1 / SFREQ)
        np.testing.assert_array_equal(detection["polarities"], [-1, 1])
        self.assertTrue((np.diff(detection["samples"]) >= .3 * SFREQ).all())

    def test_both_handles_no_peaks(self):
        result = detect_blinks(np.zeros(int(10 * SFREQ)), SFREQ, polarity="both")
        self.assertEqual(len(result["samples"]), 0)
        self.assertEqual(len(result["polarities"]), 0)

    def test_invalid_polarity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "BLINK_POLARITY"):
            detect_blinks(np.zeros(int(10 * SFREQ)), SFREQ, polarity=0)


if __name__ == "__main__":
    unittest.main()
