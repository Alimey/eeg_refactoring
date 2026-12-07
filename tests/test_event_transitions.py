"""Условия фактических переходов и согласованность индексов EEG/JSON."""

from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import config
import data_loading
from analysis_scope import result_directory
from event_filtering import filter_bad_json_events


def example():
    return [dict(type="Reference"), dict(type="Test", direction="+a", dE=3),
            dict(type="Reference"), dict(type="Test", direction="-b", dE=15),
            dict(type="Reference")]


class TransitionTests(unittest.TestCase):
    def test_return_uses_previous_test_and_final_reference_is_retained(self):
        records = example()
        original = deepcopy(records)
        kept, mask = filter_bad_json_events(records)
        np.testing.assert_array_equal(mask, [False, True, True, True, True])
        self.assertEqual([(e["direction"], e["dE"]) for e in kept],
                         [("+a", 3), ("+a", 3), ("-b", 15), ("-b", 15)])
        self.assertEqual([e["test_json_index"] for e in kept], [1, 1, 3, 3])
        self.assertEqual(records, original)

    def test_repeated_reference_does_not_create_false_transition(self):
        records = example()
        records.insert(3, dict(type="Reference"))
        kept, mask = filter_bad_json_events(records)
        np.testing.assert_array_equal(mask, [False, True, True, False, True, True])
        self.assertEqual([e["test_json_index"] for e in kept], [1, 1, 4, 4])

    def test_pause_and_initial_test_are_not_bridged(self):
        records = [dict(type="Test", direction="+a", dE=3), dict(type="input_start"),
                   dict(type="input_end"), dict(type="Reference"),
                   dict(type="Test", direction="-b", dE=15), dict(type="Reference")]
        kept, mask = filter_bad_json_events(records)
        np.testing.assert_array_equal(mask, [False, False, True, True])
        self.assertEqual([e["test_json_index"] for e in kept], [4, 4])

    def test_unknown_test_condition_is_not_replaced_with_next_test(self):
        records = example()
        records[1].pop("direction")
        _, mask = filter_bad_json_events(records)
        np.testing.assert_array_equal(mask, [False, False, False, True, True])

    def load_mock_recording(self, mode, source=None):
        records = example()
        for i, record in enumerate(records):
            record["timestamp"] = 1000 * i
        source = np.arange(5) if source is None else np.array(source)
        events = np.column_stack([500 * source, np.zeros(len(source), int), np.ones(len(source), int)])
        alignment = SimpleNamespace(eeg_indices=np.arange(len(source)), json_indices=source,
                                    residual_ms=np.zeros(len(source)))
        raw = MagicMock()
        raw.info = {"sfreq": 500.}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "center_0" / "example"
            folder.mkdir(parents=True)
            (folder / "timestamps.json").write_text(json.dumps(records))
            with patch.object(config, "EPOCH_TRANSITION", mode), \
                    patch.object(data_loading, "BASE_DATA_DIR", Path(directory)), \
                    patch.object(data_loading.mne.io, "read_raw_bdf", return_value=raw), \
                    patch.object(data_loading.mne, "events_from_annotations", return_value=(events, {})), \
                    patch.object(data_loading, "match_event_times", return_value=alignment) as match, \
                    patch.object(data_loading.mne, "Epochs") as epochs, contextlib.redirect_stdout(io.StringIO()):
                data_loading.person_process(0, "example", include_event_details=True)
                self.assertEqual(len(match.call_args.args[1]), 5)
                return epochs.call_args.kwargs

    def test_config_selects_events_and_metadata_together(self):
        for mode, expected in (("both", [1, 2, 3, 4]), ("to_test", [1, 3]), ("to_reference", [2, 4])):
            with self.subTest(mode=mode):
                kwargs = self.load_mock_recording(mode)
                np.testing.assert_array_equal(kwargs["events"][:, 0], np.array(expected) * 500)
                np.testing.assert_array_equal(kwargs["metadata"].json_index, expected)
                if mode != "both":
                    self.assertEqual(set(kwargs["metadata"].transition), {mode})
                self.assertEqual(kwargs["metadata"].direction.tolist(),
                                 ["+a" if i <= 2 else "-b" for i in expected])

    def test_missing_eeg_trigger_does_not_relabel_following_reference(self):
        kwargs = self.load_mock_recording("to_reference", [0, 2, 3, 4])
        self.assertEqual(kwargs["metadata"].test_json_index.tolist(), [1, 3])
        self.assertEqual(kwargs["metadata"].direction.tolist(), ["+a", "-b"])

    def test_modes_have_separate_output_directories(self):
        paths = []
        for mode in ("both", "to_test", "to_reference"):
            with patch.object(config, "EPOCH_TRANSITION", mode):
                paths.append(result_directory("results", 1))
        self.assertEqual(len(set(paths)), 3)
        self.assertEqual(paths[1], Path("results/1_center/to_test"))

    def test_invalid_mode_fails_before_loading_bdf(self):
        with patch.object(config, "EPOCH_TRANSITION", "typo"), \
                patch.object(data_loading.mne.io, "read_raw_bdf") as read:
            with self.assertRaisesRegex(ValueError, "EPOCH_TRANSITION"):
                data_loading.person_process(0, "example")
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
