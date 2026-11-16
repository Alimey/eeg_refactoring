from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mne
import numpy as np
from blink_detection.bad_channels import channel_report, repair_channels
from blink_detection import settings as cfg


class BadChannelTests(unittest.TestCase):
    def make_raw(self):
        rng = np.random.default_rng(10)
        names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2']
        data = rng.normal(0, 5e-6, (10, 15000))
        return mne.io.RawArray(data, mne.create_info(names, 250, 'eeg'), verbose=False)

    def test_drift_flat_noise_and_interpolation(self):
        raw = self.make_raw()
        t = raw.times
        raw._data[0] += .002 * np.sin(2 * np.pi * .15 * t)
        raw._data[1] = 0
        raw._data[2] *= 100
        report = channel_report(raw)
        self.assertIn('drift', report.iloc[0].reason)
        self.assertIn('flat', report.iloc[1].reason)
        self.assertIn('noise', report.iloc[2].reason)
        self.assertEqual(set(report.loc[report.bad, 'channel']), {'Fp1', 'Fp2', 'F3'})
        before = raw.get_data().copy()
        with patch.object(cfg, 'BAD_CHANNEL_MAX_FRACTION', .4):
            repair_channels(raw, report)
        np.testing.assert_allclose(raw.get_data()[3:], before[3:])
        self.assertLess(np.std(raw.get_data()[0]), 30e-6)
        self.assertTrue(report.iloc[:3].interpolated.all())
        self.assertEqual(raw.info['bads'], [])

    def test_clean_manual_suffix_and_guard(self):
        raw = self.make_raw()
        self.assertFalse(channel_report(raw).bad.any())
        raw.rename_channels({'Fp1': 'Fp1-A1A2'})
        report = channel_report(raw, manual=['Fp1'])
        repair_channels(raw, report)
        self.assertTrue(report.iloc[0].interpolated)
        with self.assertRaisesRegex(ValueError, 'Не найдены'):
            channel_report(raw, manual=['missing'])
        report['bad'] = True
        with self.assertRaisesRegex(ValueError, 'Слишком много'):
            repair_channels(raw, report)


if __name__ == '__main__':
    unittest.main()
