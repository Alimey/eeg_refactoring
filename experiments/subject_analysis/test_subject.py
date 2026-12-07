"""Одинаковый расчёт для отдельной записи и группы, сохранение без латентностей."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import group_analysis
import plotting
from epoch_count_analysis.test_snr import synthetic_epochs
from config import CONTRASTS, DIRECTIONS
from subject_analysis.main import save_subject
from subject_analysis.cells import cell_diagnostics
import mne


class SubjectTests(unittest.TestCase):
    def test_shared_calculation_and_output(self):
        epochs = synthetic_epochs()
        epochs.set_montage("standard_1020")
        contrasts = {(d, c): c * .5 for d in DIRECTIONS for c in CONTRASTS}
        weights = np.array([[1., .8, .7, .5, .3, .1]])
        with patch.object(group_analysis, "fit_xdawn", return_value=(weights, weights)), \
                patch.object(group_analysis, "person_process", return_value=epochs), \
                patch.object(group_analysis, "load_subject_contrasts", return_value=contrasts), \
                patch.object(group_analysis, "SUBJECTS", [(0, 0)]), contextlib.redirect_stdout(io.StringIO()):
            folder_name = group_analysis.DATA_FOLDERS_DICT[0][0]
            result, diagnostic, topography = group_analysis.analyze_subject(0, folder_name)
            group, _, _ = group_analysis.collect_subject_results()
        self.assertEqual(result["amp"], group[0]["amp"])
        self.assertEqual(result["neg_amp"], group[0]["neg_amp"])
        self.assertEqual(result["component"], group[0]["component"])
        self.assertNotIn("lat", result)
        original = deepcopy(result)
        with tempfile.TemporaryDirectory() as tmp, patch("subject_analysis.main.DPI", 50), \
                patch.object(plotting, "SAVE_DPI", 50), contextlib.redirect_stdout(io.StringIO()):
            folder = save_subject(result, diagnostic, topography, tmp, normalization="subject")
            files = {p.name for p in folder.iterdir()}
            self.assertTrue({"p100_amplitude_by_direction.png", "n145_amplitude_by_direction.png",
                             "p100_amplitude_pooled.png", "n145_amplitude_pooled.png",
                             "component_candidates.png", "component_selection.csv", "xdawn_topography.png"} <= files)
            self.assertFalse(any("latency" in name for name in files))
            table = pd.read_csv(folder / "amplitudes.csv")
            self.assertEqual(len(table), 20)
            np.testing.assert_allclose(table.p100_plot, table.p100_uv / table.p100_uv.abs().mean())
            np.testing.assert_allclose(table.n145_plot, table.n145_uv / table.n145_uv.abs().mean())
            self.assertTrue((table.n_epochs == 40).all())
        self.assertEqual(result["amp"], original["amp"])
        self.assertEqual(result["neg_amp"], original["neg_amp"])


    def test_cell_check_flags_corrupted_cell(self):
        epochs = synthetic_epochs()
        metadata = epochs.metadata.reset_index(drop=True)
        bad = ((metadata.direction == "+b") & (metadata.dE == 12)).to_numpy()
        data = epochs.get_data()
        times = epochs.times
        # В одной ячейке ответ ослаблен и на P100 наложен отрицательный сдвиг.
        data[bad] = data[bad] * .4 - 3e-6 * np.exp(-.5 * ((times - .10) / .03) ** 2)
        epochs = mne.EpochsArray(data, epochs.info, tmin=epochs.tmin, metadata=metadata, verbose=False)
        contrasts = {(d, c): c * .5 for d in DIRECTIONS for c in CONTRASTS}
        weights = np.array([[1., .8, .7, .5, .3, .1]])
        with patch.object(group_analysis, "fit_xdawn", return_value=(weights, weights)), \
                contextlib.redirect_stdout(io.StringIO()):
            result, diagnostic, _ = group_analysis.analyze_subject(0, "synthetic", epochs=epochs,
                                                                    contrast_by_cell=contrasts)
            table, waves = cell_diagnostics(epochs, diagnostic, contrasts, n_boot=100)
        flagged = table[table.p100_outlier]
        self.assertEqual(set(zip(flagged.direction, flagged.nominal_dE)), {("+b", 12)})
        self.assertLess(table.loc[flagged.index[0], "p100_uv"], 0)
        self.assertTrue(table.p100_z.notna().all())
        self.assertEqual(len(waves), 20)
        self.assertTrue((table.p100_ci_low <= table.p100_uv).all() and (table.p100_uv <= table.p100_ci_high).all())


if __name__ == "__main__":
    unittest.main()
