import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
from contrasts import load_subject_contrasts
from contrast_measures.measures import cone_contrast_pct, load_subject_measures, luminance_contrast_pct
from contrast_measures.main import output_folder, plot_measures, save_stimulus_luminance
from contrast_measures.measures import stimulus_luminance

CENTER = 28.459215, 30.0, 32.175227


class MeasureTests(unittest.TestCase):
    def test_formulas(self):
        self.assertAlmostEqual(cone_contrast_pct(CENTER, CENTER), 0.)
        scaled = tuple(1.1 * v for v in CENTER)
        self.assertAlmostEqual(luminance_contrast_pct(CENTER, scaled), 10.)
        self.assertAlmostEqual(cone_contrast_pct(CENTER, scaled), 10. * np.sqrt(3))

    def test_recording_values(self):
        measures = load_subject_measures(1, "2026_08_03")
        for direction in DIRECTIONS:
            cone = [measures["cone"][(direction, c)] for c in CONTRASTS]
            self.assertTrue(np.all(np.diff(cone) > 0))
        self.assertLess(measures["luminance"][("+b", 15)], measures["luminance"][("+a", 15)])

    def test_stimulus_luminance(self):
        table = stimulus_luminance([(1, "2026_08_03")])
        self.assertEqual(len(table), 20)
        np.testing.assert_allclose(table.luminance_change_pct.abs(), table.luminance_contrast_pct)
        plus_a = table[table.direction == "+a"].sort_values("nominal_dE")
        self.assertTrue(np.all(np.diff(plus_a.luminance_change_pct) < 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = save_stimulus_luminance(tmp, [(0, 0), (1, 0)])
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent.name, "combined_centers")
            self.assertTrue((path.parent / "stimulus_luminance.csv").is_file())

    def test_plots_and_table(self):
        records = []
        for i, recording in enumerate(["2026_08_03", "2026_08_08"]):
            records.append(dict(
                label=recording, center=1,
                contrast=load_subject_contrasts(1, recording),
                measures=load_subject_measures(1, recording),
                amp={(d, c): c / 10 + i for d in DIRECTIONS for c in CONTRASTS},
                neg_amp={(d, c): -c / 10 - i for d in DIRECTIONS for c in CONTRASTS},
            ))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = output_folder(tmp, [(1, 0), (1, 1)])
            self.assertEqual(folder.parts[-2], "1_center")
            saved = plot_measures(records, folder)
            self.assertEqual(len(saved), 8)
            self.assertTrue(all(path.is_file() for path in saved))
            table = pd.read_csv(folder / "amplitudes.csv")
            self.assertEqual(len(table), 40)
            self.assertTrue({"dE", "luminance", "cone", "p100", "n145"} <= set(table.columns))


if __name__ == "__main__":
    unittest.main()
