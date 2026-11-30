import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np
import pandas as pd

from p300_analysis.experiments.sensitivity import main
from sensitivity.analysis import (
    SAMPLE_COLUMNS, compare_conditions, epoch_blocks, presentation_blocks, snr_samples,
)
from sensitivity.group import adjacent_comparisons, group_curve, participant_snr, recording_erps


class SensitivityTests(unittest.TestCase):
    def test_center_continues_after_a_recording_fails(self):
        cfg = SimpleNamespace(CENTER=1, RECORDING=None)
        output = Path("results")
        first, last = object(), object()
        with (
            patch.object(main, "analyze_recording", side_effect=[first, FileNotFoundError("rec.bdf"), last]) as run,
            patch.object(main, "save_group") as save_group,
            patch("builtins.print") as report,
        ):
            status = main.analyze_center(cfg, ["first", "missing", "last"], output)

        self.assertEqual(status, 1)
        self.assertEqual(run.call_args_list, [call(cfg, name, output) for name in ("first", "missing", "last")])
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
        participants = participant_snr(recordings, ids, window)
        pooled = participants[participants.participant == "participant_a"]
        self.assertEqual(pooled.n_epochs.tolist(), [4, 4])
        self.assertEqual(pooled.snr_linear.tolist(), [1, 81])
        curve = group_curve(participants)
        comparisons = adjacent_comparisons(participants, .05, 123)
        self.assertEqual(curve.iloc[0].n_participants, 3)
        self.assertAlmostEqual(curve.iloc[0].mean_snr_linear, (1 + 4 + 9) / 3)
        self.assertAlmostEqual(curve.iloc[0].sd_snr_linear, np.std([1, 4, 9], ddof=1))
        self.assertEqual(len(comparisons), 16)
        self.assertEqual(comparisons.iloc[0].n_participants, 2)
        self.assertEqual(comparisons.iloc[0].mean_snr_difference, 42.5)
        self.assertEqual(comparisons.iloc[0].p_raw, .5)
        self.assertEqual(comparisons.iloc[1].status, "insufficient_participants")

        cfg = SimpleNamespace(CENTER=0, EPOCH_TRANSITION="to_test", ALPHA=.05,
                              PARTICIPANT_IDS=ids, SIGNAL_WINDOW_S=window)
        with TemporaryDirectory() as temp:
            main.save_group(cfg, recordings, Path(temp))
            folder = Path(temp) / "center_0" / "to_test" / "group"
            self.assertTrue((folder / "group_snr_by_contrast.png").is_file())
            self.assertTrue((folder / "group_adjacent_heatmap.png").is_file())

    def test_group_sign_flips_and_holm_include_all_planned_comparisons(self):
        participants = pd.DataFrame([
            (person, "+a", level, person + snr)
            for person in range(10) for level, snr in [(3, 1), (6, 4)]
        ], columns=["participant", "direction", "nominal_dE", "snr_linear"])
        result = adjacent_comparisons(participants, .05, 123).iloc[0]
        self.assertEqual(result.p_raw, 2 / 2**10)
        self.assertEqual(result.p_holm, 16 * result.p_raw)
        self.assertEqual(result.status, "significant")

    def test_both_transitions_inherit_the_test_block(self):
        records = [
            dict(type="Reference", X=28, Y_tri=30, Z=32),
            dict(type="Test", X=30, Y_tri=30, Z=32, block=0, epoch=7),
            dict(type="Reference", X=28, Y_tri=27, Z=32, block=0, epoch=8),
            dict(type="Test", X=30, Y_tri=30, Z=32, block=0, epoch=8),
        ]
        metadata = pd.DataFrame({
            "direction": ["+a"] * 3,
            "dE": [3] * 3,
            "transition": ["to_test", "to_reference", "to_test"],
            "test_json_index": [1, 1, 3],
        }, index=[7, 11, 12])
        blocks = epoch_blocks(metadata, records)
        self.assertEqual(blocks.index.tolist(), [0, 1, 2])
        self.assertEqual(blocks.protocol_block.tolist(), [7, 7, 8])
        self.assertEqual(blocks.block_start_json_index.tolist(), [1, 1, 3])
        self.assertEqual(blocks.actual_dE.nunique(), 2)

    def test_old_journal_uses_runs_and_pauses(self):
        a = dict(type="Test", direction="+a", dE=3)
        b = dict(type="Test", direction="+a", dE=6)
        records = [a, a, b, a, {"type": "input_start"}, {"type": "input_end"}, a]
        self.assertEqual(presentation_blocks(records),
                         {0: (None, 0), 1: (None, 0), 2: (None, 2), 3: (None, 3), 6: (None, 6)})

    def test_snr_uses_fixed_count_and_excludes_onset_from_noise(self):
        times = np.array([-.2, -.1, 0, .1, .2])
        signals = np.array([[1, -1, 100, 2, 0], [1, -1, 100, 4, 0]] +
                           [[1, -1, 100, 5, 0]] * 4)
        blocks = pd.DataFrame({
            "direction": ["+a"] * 6,
            "nominal_dE": [3] * 6,
            "actual_dE": [3.1] * 6,
            "protocol_block": [1, 1, 2, 2, 2, 3],
            "block_start_json_index": [1, 1, 5, 5, 5, 11],
        })
        samples = snr_samples(signals, times, blocks, (.08, .12), 2, 123)
        self.assertEqual(samples.n_available_epochs.tolist(), [2, 3, 1])
        self.assertEqual(samples.n_epochs.tolist(), [2, 2, 0])
        self.assertEqual(samples.snr_linear.iloc[:2].tolist(), [9, 25])
        self.assertTrue(np.isnan(samples.snr_linear.iloc[2]))

    def test_exact_permutations_holm_and_heatmap_sign(self):
        samples = pd.DataFrame([
            ("+a", nominal, index, nominal * 100 + index, nominal, 12, 10, value)
            for nominal, values in [(3, range(1, 9)), (6, range(20, 28)), (9, [5])]
            for index, value in enumerate(values)
        ], columns=SAMPLE_COLUMNS)
        conditions, pairs = compare_conditions(samples, .05, 123)
        self.assertEqual(len(conditions), 20)
        self.assertEqual(len(pairs), 40)
        self.assertEqual(pairs.p_raw.count(), 1)
        self.assertEqual(pairs.iloc[0].status, "significant")
        self.assertAlmostEqual(pairs.iloc[0].p_raw, 2 / math.comb(16, 8))
        self.assertAlmostEqual(pairs.iloc[0].p_holm, 40 * pairs.iloc[0].p_raw)
        self.assertEqual(pairs.iloc[1].status, "insufficient_blocks")
        fig = main.plot_heatmap(conditions, pairs, 0, "test", "to_test", .05, 10)
        try:
            axis = fig.axes[0]
            values = axis.images[0].get_array()
            self.assertEqual(values[0, 1], -19)
            self.assertEqual(values[1, 0], 19)
            self.assertTrue(values.mask[0, 2])
            self.assertIn("-19*", [label.get_text() for label in axis.texts])
        finally:
            main.plt.close(fig)


if __name__ == "__main__":
    unittest.main()
