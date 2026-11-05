"""Диагностика пустых условий без повторного расчёта SNR."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p300_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from epoch_count_analysis.counts import epoch_counts
from epoch_count_analysis.settings import Settings
from analysis_scope import result_directory
from epoch_count_analysis.test_snr import synthetic_epochs


class EpochCountsTests(unittest.TestCase):
    def test_empty_conditions_and_unmatched_labels_are_counted(self):
        epochs = synthetic_epochs()
        epochs.metadata.loc[0, ["direction", "dE"]] = [None, np.nan]
        epochs.metadata.loc[1, "dE"] = 999
        keep = ~((epochs.metadata.direction == "-b") & (epochs.metadata.dE == 15))
        epochs = epochs[np.flatnonzero(keep)]
        table = epoch_counts(epochs, 1, "test", Settings())
        self.assertEqual(len(table), 20)
        first = table[(table.direction == "+a") & (table.dE_nominal == 3)].iloc[0]
        self.assertEqual(first.available_epochs, 38)
        self.assertEqual(first.max_requested_n, 20)
        empty = table[(table.direction == "-b") & (table.dE_nominal == 15)].iloc[0]
        self.assertEqual(empty.available_epochs, 0)
        self.assertEqual(empty.max_requested_n, 0)
        self.assertTrue((table.unmatched_epochs_in_recording == 1).all())
        self.assertTrue((table.other_condition_epochs_in_recording == 1).all())
        self.assertEqual(table.available_epochs.sum(), len(epochs) - 2)

    def test_counts_only_does_not_fit_xdawn_or_overwrite_snr(self):
        import epoch_count_analysis.main as app
        epochs = synthetic_epochs()
        with tempfile.TemporaryDirectory() as directory:
            folder = result_directory(directory, 1) / "epoch_count"
            folder.mkdir(parents=True)
            previous = folder / "group_summary.csv"
            previous.write_text("previous result")
            with patch.object(sys, "argv", ["epoch_count", "--center", "1", "--counts-only", "--output-dir", directory]), patch.object(
                    app, "DATA_FOLDERS_DICT", {1: ["A", "B"]}), patch.object(
                    app, "person_process", side_effect=lambda *args: epochs.copy()) as loader, patch.object(
                    app, "run", side_effect=AssertionError("SNR must not be calculated")), patch(
                    "epoch_count_analysis.analysis.fit_xdawn", side_effect=AssertionError("xDAWN must not be fitted")), contextlib.redirect_stdout(io.StringIO()):
                app.main()
            self.assertEqual(loader.call_count, 2)
            table = pd.read_csv(folder / "epoch_counts.csv")
            self.assertEqual(len(table), 40)
            self.assertEqual(set(table.recording), {"A", "B"})
            self.assertEqual(set(table.available_epochs), {40})
            self.assertEqual(previous.read_text(), "previous result")


if __name__ == "__main__":
    unittest.main()
