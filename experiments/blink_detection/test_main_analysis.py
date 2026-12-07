"""Исключение морганий до вызова основного анализа."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd
from blink_detection import main_analysis as analysis
from analysis_scope import result_directory


def epochs_and_table():
    epochs = mne.EpochsArray(
        np.broadcast_to(np.array([1., 1000., 3.])[:, None, None], (3, 1, 11)).copy(),
        mne.create_info(['Oz'], 10., 'eeg'), tmin=-.2,
        metadata=pd.DataFrame(dict(eeg_time_ms=[1000., 2000., 3000.],
                                   direction=['+a'] * 3, dE=[3] * 3)), verbose=False)
    table = epochs.metadata.copy()
    table['blink_epoch'] = [False, True, False]
    # Последняя эпоха чиста по полному окну независимо от отдельного ptp-флага.
    table['ptp_over_threshold'] = [False, True, True]
    return epochs, table


class CleanAnalysisTests(unittest.TestCase):
    def test_removes_artifact_before_average_preserves_metadata_and_input(self):
        epochs, table = epochs_and_table()
        clean = analysis.exclude_blink_epochs(epochs, table)
        np.testing.assert_allclose(clean.average().data, 2.)
        self.assertEqual(clean.metadata.eeg_time_ms.tolist(), [1000., 3000.])
        self.assertEqual(len(epochs), 3)

    def test_no_blinks_all_blinks_and_wrong_epoch_order(self):
        epochs, table = epochs_and_table()
        table['blink_epoch'] = False
        self.assertEqual(len(analysis.exclude_blink_epochs(epochs, table)), 3)
        table['blink_epoch'] = True
        with self.assertRaisesRegex(ValueError, 'не осталось эпох'):
            analysis.exclude_blink_epochs(epochs, table)
        with self.assertRaisesRegex(ValueError, 'не соответствует'):
            analysis.exclude_blink_epochs(epochs, table.iloc[::-1])

    def test_main_analysis_receives_only_retained_epochs(self):
        epochs, table = epochs_and_table()
        center, index = 0, 0
        recording = analysis.DATA_FOLDERS_DICT[center][index]
        with tempfile.TemporaryDirectory() as root:
            def detect(*args, **kwargs):
                self.assertIs(kwargs['epochs'], epochs)
                folder = result_directory(root, center) / recording
                folder.mkdir(parents=True)
                table.to_csv(folder / 'epochs.csv', index=False)
                return dict(center=center, recording=recording)
            with patch.object(analysis, 'person_process', return_value=epochs), \
                    patch.object(analysis.cfg, 'INTERPOLATE_BAD_CHANNELS', False), \
                    patch.object(analysis, 'analyze_recording', side_effect=detect), \
                    patch.object(analysis, 'analyze_subject', return_value=({}, {}, ())) as analyze:
                _, _, _, summaries = analysis.collect_clean_results([(center, index)], Path(root))
            clean = analyze.call_args.kwargs['epochs']
            np.testing.assert_allclose(clean.average().data, 2.)
            self.assertEqual(summaries[0]['epochs_excluded'], 1)
            folder = result_directory(root, center) / recording
            self.assertEqual(len(pd.read_csv(folder / 'excluded_epochs.csv')), 1)
            self.assertEqual(len(pd.read_csv(folder / 'retained_epochs.csv')), 2)


if __name__ == '__main__':
    unittest.main()
