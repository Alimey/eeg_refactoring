from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np
import pandas as pd

from p300_analysis.experiments.sensitivity import main
from sensitivity.analysis import (
    amplitude_snr, epoch_conditions, power_snr, snr_windows,
)
from sensitivity.group import adjacent_comparisons, group_curve, participant_snr, recording_erps


class SensitivityTests(unittest.TestCase):
    def test_center_continues_after_a_recording_fails(self):
        cfg = SimpleNamespace(CENTER=1)
        output = Path("results")
        first, last = object(), object()
        with (
            patch.object(main, "analyze_recording", side_effect=[first, FileNotFoundError("rec.bdf"), last]) as run,
            patch.object(main, "save_group") as save_group,
            patch("builtins.print") as report,
        ):
            status = main.analyze_center(cfg, ["first", "missing", "last"], output)

        self.assertEqual(status, 1)
        self.assertEqual(run.call_args_list, [call(cfg, name) for name in ("first", "missing", "last")])
        save_group.assert_called_once_with(cfg, {"first": first, "last": last}, output)
        report.assert_any_call("Центр 1. Обработано записей: 2 из 3", flush=True)

    def test_group_averages_recordings_per_person_and_pairs_only_complete_people(self):
        times = np.array([-.2, -.1, 0, .1, .2])
        window = (.08, .12)

        def waveforms(amplitudes, repeats):
            signals = np.array([[1, -1, 0, amp, 0] for amp in amplitudes for _ in range(repeats)])
            epochs = pd.DataFrame({"direction": "+a", "nominal_dE": np.repeat([3, 6][:len(amplitudes)], repeats),
                                   "actual_dE": np.repeat([2.8, 4.4][:len(amplitudes)], repeats)})
            return times, recording_erps(signals, epochs)

        recordings = {"first": waveforms([2, 6], 1), "repeat": waveforms([-2, 10], 3),
                      "second": waveforms([2, 3], 1), "third": waveforms([3], 1)}
        ids = {"first": "participant_a", "repeat": "participant_a"}
        participants = participant_snr(recordings, ids, window, window)
        pooled = participants[participants.participant == "participant_a"]
        self.assertEqual(pooled.n_epochs.tolist(), [4, 4])
        self.assertEqual(pooled.snr_linear.tolist(), [1, 81])
        curve = group_curve(participants)
        comparisons = adjacent_comparisons(participants, "snr_linear", 123)
        self.assertEqual(curve.iloc[0].n_participants, 3)
        self.assertAlmostEqual(curve.iloc[0].mean_snr_linear, (1 + 4 + 9) / 3)
        self.assertAlmostEqual(curve.iloc[0].sd_snr_linear, np.std([1, 4, 9], ddof=1))
        self.assertEqual(len(comparisons), 16)
        self.assertEqual(comparisons.iloc[0].n_participants, 2)
        self.assertEqual(comparisons.iloc[0].mean_snr_difference, 42.5)
        self.assertEqual(comparisons.iloc[0].p_raw, .5)
        self.assertTrue(np.isnan(comparisons.iloc[1].p_raw))

        cfg = SimpleNamespace(CENTER=0, EPOCH_TRANSITION="to_test", PARTICIPANT_IDS=ids,
                              SIGNAL_WINDOW_S=window, N145_WINDOW_S=window)
        with TemporaryDirectory() as temp:
            main.save_group(cfg, recordings, Path(temp))
            folder = Path(temp) / "center_0" / "to_test" / "group"
            self.assertTrue((folder / "group_snr_by_contrast.png").is_file())
            self.assertTrue((folder / "group_adjacent_heatmap.png").is_file())
            self.assertTrue((folder / "group_adjacent_heatmap_amplitude.png").is_file())
            self.assertFalse((folder.parent.parent / "first").exists())

    def test_group_pairwise_test_uses_exact_sign_flips(self):
        participants = pd.DataFrame([
            (person, "+a", level, person + snr)
            for person in range(10) for level, snr in [(3, 1), (6, 4)]
        ], columns=["participant", "direction", "nominal_dE", "snr_linear"])
        result = adjacent_comparisons(participants, "snr_linear", 123).iloc[0]
        self.assertEqual(result.p_raw, 2 / 2**10)

    def test_actual_contrast_uses_the_reference_for_each_transition(self):
        records = [
            dict(type="Reference", X=28, Y_tri=30, Z=32),
            dict(type="Test", X=30, Y_tri=30, Z=32),
            dict(type="Reference", X=28, Y_tri=27, Z=32),
        ]
        metadata = pd.DataFrame({
            "direction": ["+a", "+a"], "dE": [3, 3],
            "transition": ["to_test", "to_reference"], "test_json_index": [1, 1],
        }, index=[7, 11])
        conditions = epoch_conditions(metadata, records)
        self.assertEqual(conditions.index.tolist(), [0, 1])
        self.assertEqual(conditions.actual_dE.nunique(), 2)

    def test_power_and_amplitude_use_distinct_numerators(self):
        times = np.arange(-200, 301) / 1000
        erp_uv = np.zeros(len(times))
        erp_uv[times < 0] = np.tile([-2, 2], 100)
        erp_uv[times == 0] = 100
        erp_uv -= 6 * np.exp(-((times - .145) / .008) ** 2)
        erp = erp_uv * 1e-6
        response, noise = snr_windows(times, (.06, .21))
        power = power_snr(erp, response, noise)
        amplitude, latency, rms, snr = amplitude_snr(erp, times, noise, (.12, .21))
        self.assertAlmostEqual(power, np.mean(erp_uv[response] ** 2) / 4)
        self.assertAlmostEqual(amplitude, 6)
        self.assertAlmostEqual(latency, 145)
        self.assertAlmostEqual(rms, 2)
        self.assertAlmostEqual(snr, 3)

    def test_amplitude_is_unavailable_without_negative_peak(self):
        times = np.arange(-200, 301) / 1000
        _, noise = snr_windows(times, (.06, .21))
        erp = np.ones(len(times)) * 1e-6
        amplitude, latency, rms, snr = amplitude_snr(erp, times, noise, (.12, .21))
        self.assertTrue(np.isnan([amplitude, latency, snr]).all())
        self.assertAlmostEqual(rms, 1)


if __name__ == "__main__":
    unittest.main()
