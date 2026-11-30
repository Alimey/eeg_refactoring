import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import mne
import numpy as np
import pandas as pd

from p300_analysis.experiments.sensitivity import main
import config
import group_analysis
from sensitivity.analysis import (
    DEFAULT_COMPONENT_WINDOWS, amplitude_snr, epoch_conditions, power_snr, snr_windows,
)
from sensitivity.group import (
    adjacent_comparisons, group_curve, participant_snr, recording_erps,
)


class SensitivityTests(unittest.TestCase):
    def test_recording_uses_main_xdawn_component_and_erp_polarity(self):
        times = np.arange(-50, 201) / 250
        erp = (3 * np.exp(-((times - .100) / .014) ** 2)
               - 2 * np.exp(-((times - .160) / .016) ** 2)) * 1e-6
        data = np.stack([np.zeros_like(erp), -erp])
        metadata = pd.DataFrame({"direction": ["+a", "+a"], "dE": [3, 3],
                                 "transition": ["to_test", "to_reference"], "test_json_index": [1, 1]})
        epochs = mne.EpochsArray(np.stack([data, data]), mne.create_info(["Fz", "Cz"], 250, "eeg"),
                                 tmin=-.2, metadata=metadata, verbose=False)
        recording = config.DATA_FOLDERS_DICT[0][0]
        journal = [dict(X=28, Y_tri=30, Z=32), dict(X=30, Y_tri=30, Z=32), dict(X=28, Y_tri=30, Z=32)]
        with TemporaryDirectory() as temp:
            base = Path(temp)
            folder = base / "center_0" / recording
            folder.mkdir(parents=True)
            (folder / "timestamps.json").write_text(json.dumps(journal))
            with (
                patch.object(config, "EPOCH_TRANSITION", "both"),
                patch.dict(group_analysis.SUBJECT_COMPONENTS, {(0, 0): 2}),
                patch.object(group_analysis, "fit_xdawn", return_value=(np.eye(2), np.eye(2))),
                patch.object(main, "BASE_DATA_DIR", base),
                patch.object(main, "person_process", return_value=epochs) as load,
            ):
                _, diagnostic, _ = group_analysis.analyze_subject(0, recording, epochs=epochs, contrast_by_cell={})
                _, conditions = main.analyze_recording(0, recording)

        load.assert_called_once_with(0, recording)
        self.assertEqual(diagnostic["component"], 2)
        self.assertEqual(diagnostic["sign"], -1)
        np.testing.assert_allclose(conditions.iloc[0].erp_sum / 2, diagnostic["erp"] * 1e-6, atol=1e-15)

    def test_center_continues_after_a_recording_fails(self):
        first, last = object(), object()
        with (
            patch.object(main, "analyze_recording", side_effect=[first, FileNotFoundError("rec.bdf"), last]) as run,
            patch("builtins.print") as report,
        ):
            summaries = main.analyze_center(1, ["first", "missing", "last"])

        self.assertEqual(summaries, {"first": first, "last": last})
        self.assertEqual(run.call_args_list, [call(1, name) for name in ("first", "missing", "last")])
        report.assert_any_call("Центр 1. Обработано записей: 2 из 3", flush=True)

    def test_group_averages_recordings_per_person_and_pairs_only_complete_people(self):
        times = np.arange(-4, 7) / 20
        windows = {"P100": (.08, .12), "N145": (.12, .19)}

        def waveforms(amplitudes, repeats):
            signals = np.array([
                [1, -1, 1, -1, 0, 0, amp, -amp, 0, 0, 0]
                for amp in amplitudes for _ in range(repeats)
            ])
            epochs = pd.DataFrame({"direction": "+a", "nominal_dE": np.repeat([3, 6][:len(amplitudes)], repeats),
                                   "actual_dE": np.repeat([2.8, 4.4][:len(amplitudes)], repeats)})
            return times, recording_erps(signals, epochs)

        recordings = {"first": waveforms([2, 6], 1), "repeat": waveforms([-2, 10], 3),
                      "second": waveforms([2, 3], 1), "third": waveforms([3], 1)}
        ids = {"first": "participant_a", "repeat": "participant_a"}
        participants = participant_snr(recordings, ids, windows)
        self.assertEqual(set(participants.component), {"P100", "N145"})
        p100 = participants[participants.component == "P100"]
        pooled = p100[(p100.participant == "participant_a") & (p100.nominal_dE > 0)]
        self.assertEqual(pooled.n_epochs.tolist(), [4, 4])
        self.assertEqual(pooled.snr_linear.tolist(), [1, 81])
        curve = group_curve(p100)
        comparisons = adjacent_comparisons(p100, "snr_linear", 123)
        self.assertEqual(curve.iloc[0].n_participants, 3)
        self.assertAlmostEqual(curve.iloc[0].mean_snr_linear, (1 + 4 + 9) / 3)
        self.assertAlmostEqual(curve.iloc[0].sd_snr_linear, np.std([1, 4, 9], ddof=1))
        self.assertEqual(len(comparisons), 20)
        self.assertEqual(comparisons.iloc[1].n_participants, 2)
        self.assertEqual(comparisons.iloc[1].mean_snr_difference, 42.5)
        self.assertEqual(comparisons.iloc[1].p_raw, .5)
        self.assertTrue(np.isnan(comparisons.iloc[2].p_raw))
        amplitude_pairs = adjacent_comparisons(p100, "snr_amplitude", 123)
        self.assertEqual(amplitude_pairs.iloc[1].n_participants, 2)
        self.assertEqual(pooled.peak_source.iloc[0], "window_extremum")

        cfg = SimpleNamespace(CENTER=0, PARTICIPANT_IDS=ids,
                              P100_WINDOW_S=windows["P100"], N145_WINDOW_S=windows["N145"])
        with TemporaryDirectory() as temp, patch.object(config, "EPOCH_TRANSITION", "to_test"):
            folder = Path(temp) / "center_0" / "to_test" / "group"
            main.save_group(cfg, participants, folder, windows, "центр 0")
            for component in ("p100", "n145"):
                self.assertTrue((folder / f"group_snr_by_contrast_{component}.png").is_file())
                for method in ("power", "amplitude"):
                    self.assertTrue((folder / f"group_adjacent_heatmap_{component}_{method}.png").is_file())
            saved = pd.read_csv(folder / "group_adjacent_comparisons.csv")
            self.assertEqual(saved.groupby(["component", "metric"]).size().tolist(), [20] * 4)
            self.assertFalse((folder.parent.parent / "first").exists())

    def test_all_centers_runs_one_group_analysis_on_all_recordings(self):
        times = np.arange(-4, 7) / 20
        windows = {"P100_WINDOW_S": (.08, .12), "N145_WINDOW_S": (.12, .19)}

        def waveforms(levels, amplitudes, count):
            signals = np.array([
                [1, -1, 1, -1, 0, 0, amp, -amp, 0, 0, 0]
                for amp in amplitudes for _ in range(count)
            ])
            epochs = pd.DataFrame({"direction": "+a", "nominal_dE": np.repeat(levels, count),
                                   "actual_dE": np.repeat(levels, count)})
            return times, recording_erps(signals, epochs)

        recordings = [
            {"same_date": waveforms([3, 6], [1, 2], 2), "a": waveforms([3], [2], 2)},
            {"same_date": waveforms([3, 6], [2, 3], 2), "b": waveforms([3, 6], [4, 5], 6)},
        ]
        ids = {(0, "a"): "P1", (1, "b"): "P1"}
        cfg = SimpleNamespace(ALL_CENTERS=True, PARTICIPANT_IDS=ids, **windows)
        registry = {0: ["same_date", "a"], 1: ["same_date", "b"]}
        with (
            TemporaryDirectory() as temp,
            patch.object(config, "EPOCH_TRANSITION", "to_test"),
            patch.object(main, "DATA_FOLDERS_DICT", registry),
            patch.object(main, "analyze_center", side_effect=recordings),
        ):
            output = Path(temp)
            self.assertEqual(main.analyze_centers(cfg, [0, 1], output), 0)
            self.assertEqual({entry.name for entry in output.iterdir()}, {"combined_centers", "indivisual_SNR"})
            folder = output / "combined_centers" / "to_test" / "group"
            self.assertEqual(len(list(folder.glob("group_adjacent_heatmap_*.png"))), 4)
            self.assertEqual(len(list(folder.glob("group_snr_by_contrast_*.png"))), 2)
            individual = output / "indivisual_SNR" / "combined_centers" / "to_test" / "n145_amplitude"
            self.assertTrue((individual / "all_participants.png").is_file())
            self.assertTrue((individual / "all_participants_amplitude.png").is_file())
            self.assertTrue((individual / "all_participants_noise.png").is_file())
            people = sorted(path for path in individual.iterdir() if path.is_dir())
            self.assertEqual(len(people), 3)
            for person in people:
                self.assertEqual({path.name for path in person.iterdir()}, {"snr_n145_amplitude.png"})
            participants = pd.read_csv(folder / "participant_snr.csv")
            comparisons = pd.read_csv(folder / "group_adjacent_comparisons.csv")

        self.assertEqual(participants.participant.nunique(), 3)
        lower = participants[(participants.participant == "shared/P1") & (participants.nominal_dE == 3)]
        self.assertTrue(lower.n_epochs.eq(8).all())
        self.assertTrue(lower.snr_linear.eq(12.25).all())
        result = comparisons[(comparisons.component == "P100") & (comparisons.metric == "power") & (comparisons.nominal_dE_lower == 3)].iloc[0]
        self.assertEqual(result.n_participants, 3)
        self.assertAlmostEqual(result.mean_snr_difference, (3 + 5 + (25 - 12.25)) / 3)

    def test_individual_plots_use_n145_amplitude_and_average_each_person_by_contrast(self):
        participants = pd.DataFrame([
            ("P1", "P100", "+a", 3, 100, 100, 100, 1),
            ("P1", "N145", "+a", 3, 200, 2, 4, 2),
            ("P1", "N145", "-a", 3, 400, 4, 12, 3),
            ("P1", "N145", "+b", 3, 500, np.nan, 999, 0),
            ("P1", "N145", "+b", 6, 600, 6, 6, 1),
            ("P2", "N145", "+a", 3, 800, 8, 16, 2),
        ], columns=["participant", "component", "direction", "nominal_dE", "snr_linear", "snr_amplitude",
                    "peak_amplitude_uv", "noise_rms_uv"])

        figures = []

        def capture(curves, title, transition, **kwargs):
            figures.append((dict(curves), kwargs))
            return main.plt.figure()

        with TemporaryDirectory() as temp, patch.object(main, "plot_n145_curves", side_effect=capture):
            main.save_individual_snr(participants, Path(temp), "Reference → Test")

        directions = figures[0][0]
        self.assertEqual(list(directions), config.DIRECTIONS)
        self.assertEqual(directions["+a"].at[3], 2)
        self.assertEqual(directions["-a"].at[3], 4)
        snr, amplitude, noise = figures[-3:]
        self.assertEqual(snr[0]["P1"].to_dict(), {3: 3, 6: 6})
        self.assertEqual(snr[0]["P2"].to_dict(), {3: 8})
        self.assertEqual(amplitude[0]["P1"].to_dict(), {3: 8, 6: 6})
        self.assertEqual(noise[0]["P1"].to_dict(), {3: 2.5, 6: 1})
        self.assertTrue(snr[1]["show_control"])
        self.assertFalse(amplitude[1]["show_control"] or noise[1]["show_control"])

    def test_noise_control_uses_the_same_first_contrast_epochs_and_pairs_with_three(self):
        times = np.arange(-200, 301) / 1000
        background = np.tile([-1., 1.], 251)[:len(times)]
        pulse = 8 * np.exp(-((times - .100) / .008) ** 2)
        metadata = pd.DataFrame({"direction": ["+a"] * 4, "nominal_dE": [3] * 4, "actual_dE": [2.8] * 4})
        recordings = {}
        for person, scale in (("a", 1), ("b", 2)):
            signals = np.array([pulse + scale * weight * background for weight in (1, 2, 4, 8)]) * 1e-6
            recordings[person] = times, recording_erps(signals, metadata)

        participants = participant_snr(recordings, {}, DEFAULT_COMPONENT_WINDOWS, seed=123)
        pd.testing.assert_frame_equal(
            participants, participant_snr(recordings, {}, DEFAULT_COMPONENT_WINDOWS, seed=123),
        )
        p100 = participants[participants.component == "P100"]
        zero = p100[p100.nominal_dE == 0]
        self.assertTrue(zero.peak_source.eq("noise_surrogate").all())
        np.testing.assert_allclose(zero.snr_linear, [1, 1])
        for metric in ("snr_linear", "snr_amplitude"):
            first = adjacent_comparisons(p100, metric, 123).iloc[0]
            self.assertEqual((first.nominal_dE_lower, first.nominal_dE_higher), (0, 3))
            self.assertEqual(first.n_participants, 2)
            self.assertTrue(np.isfinite(first.p_raw))

    def test_group_pairwise_test_uses_exact_sign_flips(self):
        participants = pd.DataFrame([
            (person, "+a", level, person + snr)
            for person in range(10) for level, snr in [(3, 1), (6, 4)]
        ], columns=["participant", "direction", "nominal_dE", "snr_linear"])
        result = adjacent_comparisons(participants, "snr_linear", 123).iloc[1]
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

    def test_power_and_amplitude_for_each_peak_use_their_own_window(self):
        times = np.arange(-200, 301) / 1000
        erp_uv = np.zeros(len(times))
        erp_uv[times < 0] = np.tile([-2, 2], 100)
        erp_uv[times == 0] = 100
        erp_uv += 4 * np.exp(-((times - .100) / .005) ** 2)
        erp_uv -= 6 * np.exp(-((times - .145) / .008) ** 2)
        erp = erp_uv * 1e-6
        for component, expected_amp, expected_latency in (("P100", 4, 100), ("N145", 6, 145)):
            with self.subTest(component=component):
                window = DEFAULT_COMPONENT_WINDOWS[component]
                response, noise = snr_windows(times, window, component)
                boundary = response[times == .120].item()
                self.assertEqual(boundary, component == "N145")
                power = power_snr(erp, response, noise)
                amplitude, latency, rms, snr, source = amplitude_snr(erp, times, noise, component, window)
                self.assertAlmostEqual(power, np.mean(erp_uv[response] ** 2) / 4)
                self.assertAlmostEqual(amplitude, expected_amp)
                self.assertAlmostEqual(latency, expected_latency)
                self.assertAlmostEqual(rms, 2)
                self.assertAlmostEqual(snr, expected_amp / 2)
                self.assertEqual(source, "local_peak")

    def test_amplitude_uses_window_extremum_even_with_opposite_polarity(self):
        times = np.arange(-200, 301) / 1000
        for component, sign in (("P100", 1), ("N145", -1)):
            with self.subTest(component=component):
                window = DEFAULT_COMPONENT_WINDOWS[component]
                response, noise = snr_windows(times, window, component)
                erp = np.ones(len(times)) * 1e-6
                erp[response] = -sign * 2e-6
                amplitude, latency, rms, snr, source = amplitude_snr(erp, times, noise, component, window)
                self.assertAlmostEqual(amplitude, -2)
                self.assertAlmostEqual(latency, window[0] * 1000)
                self.assertAlmostEqual(rms, 1)
                self.assertAlmostEqual(snr, -2)
                self.assertEqual(source, "window_extremum")


if __name__ == "__main__":
    unittest.main()
