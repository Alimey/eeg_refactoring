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
from color_distance.analysis import condition_means, subject_table
from color_distance.main import save_results


def synthetic_results():
    """N145 = −0.1·dE·вес направления + шум; 3 человека в центре 0, 2 — в центре 1."""
    rng = np.random.default_rng(4)
    weights = {"+a": 1.2, "-a": 1.1, "+b": .8, "-b": .7}
    results, de = [], {}
    for center, count in ((0, 3), (1, 2)):
        for i in range(count):
            label = f"c{center}_s{i}"
            neg = {(d, c): -.1 * c * weights[d] + rng.normal(0, .05) for d in DIRECTIONS for c in CONTRASTS}
            results.append(dict(center=center, label=label, neg_amp=neg, amp={k: -v for k, v in neg.items()}))
            de[center, label] = {"dE_CAM16_UCS": {(d, c): float(c) for d in DIRECTIONS for c in CONTRASTS},
                                 "dE_CAM16_UCS_Huang2015": {(d, c): 1.41 * c ** .63 for d in DIRECTIONS for c in CONTRASTS}}
    results[0]["neg_amp"][("+a", 3)] = np.nan
    return results, de


class ColorDistanceTests(unittest.TestCase):
    def test_forty_condition_means(self):
        results, de = synthetic_results()
        table = subject_table(results, de)
        means = condition_means(table)
        self.assertEqual(len(means), 40)
        cell = means[(means.center == 0) & (means.direction == "+a") & (means.nominal_dE == 3)].iloc[0]
        self.assertEqual(cell.n_subjects, 2)
        expected = -np.mean([r["neg_amp"][("+a", 6)] for r in results if r["center"] == 0])
        got = means[(means.center == 0) & (means.direction == "+a") & (means.nominal_dE == 6)].distance.iloc[0]
        self.assertAlmostEqual(got, expected)

    def test_outputs_and_correlations(self):
        results, de = synthetic_results()
        table = subject_table(results, de)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            _, stats_table = save_results(table, folder)
            files = {p.name for p in folder.iterdir()}
        self.assertTrue({"subject_values.csv", "condition_means.csv", "correlations.csv",
                         "distance_vs_dE_CAM16_UCS.png", "distance_vs_dE_CAM16_UCS_Huang2015.png"} <= files)
        overall = stats_table[stats_table.scope == "all"]
        self.assertTrue((overall.pearson_r > .8).all())
        self.assertTrue((overall.pearson_r_ci_low <= overall.pearson_r).all())
        expected = {"all", "center 0", "center 1"} | {f"center {c} {d}" for c in (0, 1) for d in DIRECTIONS}
        self.assertEqual(set(stats_table.scope), expected)
        series = stats_table[stats_table.scope == "center 1 -b"]
        self.assertTrue((series.n_points == 5).all() and (series.pearson_r > .8).all())
        self.assertTrue((stats_table[stats_table.scope == "all"].n_points == 40).all())


if __name__ == "__main__":
    unittest.main()
