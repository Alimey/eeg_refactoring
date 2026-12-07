"""Синхронизация с известными пропусками, дублями и дрейфом часов."""

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_loading
from event_alignment import MATCH_TOLERANCE_MS, match_event_times
from event_filtering import filter_bad_json_events


class EventAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4308)
        self.json = np.r_[0., np.cumsum(self.rng.uniform(800, 1200, 4200))]
        self.json[2200:] += 250000
        self.eeg = 10000 + self.json * 1.00015 + self.rng.normal(0, 10, len(self.json))

    def assert_pairs(self, eeg, expected, timestamps=None):
        result = match_event_times(eeg, self.json if timestamps is None else timestamps)
        self.assertTrue((np.diff(result.eeg_indices) > 0).all())
        self.assertTrue((np.diff(result.json_indices) > 0).all())
        np.testing.assert_array_equal(expected[result.eeg_indices], result.json_indices)
        self.assertTrue((abs(result.residual_ms) < MATCH_TOLERANCE_MS).all())
        return result

    def test_intact_stream_and_clock_drift(self):
        result = self.assert_pairs(self.eeg, np.arange(len(self.eeg)))
        self.assertEqual(len(result.eeg_indices), len(self.eeg))
        self.assertAlmostEqual(result.clock_rate, 1 / 1.00015, places=6)

    def test_missing_triggers_in_multiple_internal_locations(self):
        missing = np.r_[np.arange(2100, 2108), np.arange(3400, 3403)]
        expected = np.delete(np.arange(len(self.eeg)), missing)
        result = self.assert_pairs(self.eeg[expected], expected)
        self.assertEqual(len(result.eeg_indices), len(expected))

    def test_equal_counts_with_missing_and_extra_internal_triggers(self):
        expected = np.delete(np.arange(len(self.eeg)), np.arange(2300, 2308))
        eeg = np.r_[self.eeg[expected], self.eeg[1000] + np.arange(1, 9) * 20]
        expected = np.r_[expected, [-1] * 8]
        order = np.argsort(eeg)
        result = self.assert_pairs(eeg[order], expected[order])
        self.assertEqual(len(result.eeg_indices), len(self.eeg) - 8)

    def test_cropped_recording(self):
        expected = np.arange(300, len(self.eeg) - 200)
        result = self.assert_pairs(self.eeg[expected], expected)
        self.assertEqual(len(result.eeg_indices), len(expected))

    def test_duplicate_trigger_cannot_reuse_json_event(self):
        eeg = np.r_[self.eeg, self.eeg[1000] + 30]
        expected = np.r_[np.arange(len(self.eeg)), -1]
        order = np.argsort(eeg)
        result = self.assert_pairs(eeg[order], expected[order])
        self.assertEqual(len(result.json_indices), len(self.json))

    def test_large_time_origins(self):
        result = self.assert_pairs(self.eeg + 1e12, np.arange(len(self.eeg)), self.json + 2e12)
        self.assertEqual(len(result.eeg_indices), len(self.eeg))

    def test_wrong_recording_and_clock_jump_are_rejected(self):
        wrong = np.r_[0., np.cumsum(self.rng.uniform(800, 1200, 4200))]
        jumped = self.eeg.copy()
        jumped[2200:] += 3000
        for eeg in (wrong, jumped):
            with self.subTest(eeg=eeg[:2]), self.assertRaisesRegex(ValueError, "синхронизац"):
                match_event_times(eeg, self.json)

    def test_periodic_ambiguous_crop_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Неоднозначная"):
            match_event_times(np.arange(400) * 1000., np.arange(600) * 1000.)

    def test_invalid_inputs_are_rejected(self):
        for eeg in ([1, 2], [1, 1, 2], [3, 2, 1], [1, np.nan, 3]):
            with self.subTest(eeg=eeg), self.assertRaises(ValueError):
                match_event_times(eeg, self.json)

    def test_all_recording_schedules_with_simulated_trigger_losses(self):
        paths = sorted(Path(data_loading.BASE_DATA_DIR).glob('center_*/*/timestamps.json'))
        self.assertGreaterEqual(len(paths), 9)
        for path in paths:
            with self.subTest(recording=str(path.relative_to(data_loading.BASE_DATA_DIR))):
                records = json.loads(path.read_text(encoding='utf-8'))
                times = np.array([r['timestamp'] for r in records if r.get('type') in ('Reference', 'Test')])
                source = np.arange(2, len(times) - 3)
                source = source[~np.isin(source, np.arange(len(times) // 2, len(times) // 2 + 8))]
                eeg = 15000 + times[source] * 1.00008 + self.rng.uniform(-20, 20, len(source))
                eeg = np.r_[eeg, eeg[1000] + 150]
                expected = np.r_[source, -1]
                order = np.argsort(eeg)
                result = self.assert_pairs(eeg[order], expected[order], times)
                self.assertEqual(len(result.eeg_indices), len(source))

    def test_cleanup_follows_json_indices_after_internal_gap(self):
        path = Path(data_loading.BASE_DATA_DIR) / 'center_1/2026_08_03/timestamps.json'
        records = json.loads(path.read_text(encoding='utf-8'))
        filtered, keep = filter_bad_json_events(records)
        original = np.array([i for i, r in enumerate(records) if r.get('type') in ('Reference', 'Test')])
        times = np.array([records[i]['timestamp'] for i in original])
        missing = np.arange(2300, 2308)
        source_indices = np.delete(np.arange(len(times)), missing)
        samples = np.rint((times[source_indices] + 10000) * .5).astype(int)
        events = np.column_stack([samples, np.zeros(len(samples), int), np.ones(len(samples), int)])
        raw = MagicMock()
        raw.info = {'sfreq': 500.}
        with patch.object(data_loading.mne.io, 'read_raw_bdf', return_value=raw), patch.object(
                data_loading.mne, 'events_from_annotations', return_value=(events, {'In 8': 1})), patch.object(
                data_loading.mne, 'Epochs') as epochs, contextlib.redirect_stdout(io.StringIO()):
            data_loading.person_process(1, '2026_08_03', include_event_details=True, transition="both")
        kwargs = epochs.call_args.kwargs
        expected = source_indices[keep[source_indices]]
        np.testing.assert_array_equal(kwargs['events'][:, 0], samples[keep[source_indices]])
        metadata = kwargs['metadata']
        np.testing.assert_array_equal(metadata.json_index, original[expected])
        labeled = dict(zip(np.flatnonzero(keep), filtered))
        self.assertEqual(list(metadata.direction), [labeled[i]['direction'] for i in expected])
        self.assertEqual(list(metadata.dE), [labeled[i]['dE'] for i in expected])
        self.assertTrue((abs(metadata.alignment_error_ms) < 50).all())
        self.assertEqual(kwargs['baseline'], (-.2, 0))
        self.assertEqual((kwargs['tmin'], kwargs['tmax']), (-.2, .8))
        raw.filter.assert_called_once_with(.5, 70.)
        raw.notch_filter.assert_called_once_with([50, 100, 150])


if __name__ == '__main__':
    unittest.main()
