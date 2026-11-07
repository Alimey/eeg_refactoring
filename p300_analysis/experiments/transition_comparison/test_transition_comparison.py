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
import mne
import numpy as np
import pandas as pd

from config import DIRECTIONS
from transition_comparison.analysis import subject_waves
from transition_comparison.main import save_results


def pulse(times, p_ms, n_ms, gain):
    return gain * (3 * np.exp(-.5 * ((times - p_ms / 1000) / .012) ** 2)
                   - 2 * np.exp(-.5 * ((times - n_ms / 1000) / .015) ** 2))


def synthetic_epochs(seed=5, flip=1.0):
    """to_test: P100 100 мс, N145 150 мс; to_reference слабее и позже: 120 и 175 мс."""
    rng = np.random.default_rng(seed)
    sfreq = 250.
    times = np.arange(-50, 201) / sfreq
    channels = np.array([1., .8, .7, .5, .3, .1]) * flip
    shapes = {"to_test": pulse(times, 100, 150, 1.0), "to_reference": pulse(times, 120, 175, .6)}
    data, metadata = [], []
    for transition, shape in shapes.items():
        for direction in DIRECTIONS:
            for _ in range(60):
                metadata.append(dict(direction=direction, dE=3, transition=transition))
                data.append((channels[:, None] * shape + rng.normal(0, 1, (6, len(times)))) * 1e-6)
    info = mne.create_info(["O1", "O2", "Oz", "P3", "P4", "Pz"], sfreq, "eeg")
    return mne.EpochsArray(np.asarray(data), info, tmin=-.2, baseline=(-.2, 0),
                           metadata=pd.DataFrame(metadata), verbose=False)


class TransitionTests(unittest.TestCase):
    def test_peaks_per_transition_and_outputs(self):
        entries = [(f"s{i}", subject_waves(synthetic_epochs(i, flip))) for i, flip in ((1, 1.), (2, -1.))]
        for _, entry in entries:
            to_test, to_ref = entry["peaks"]["to_test", "all"], entry["peaks"]["to_reference", "all"]
            self.assertAlmostEqual(to_test["p100_ms"], 100, delta=8)
            self.assertAlmostEqual(to_test["n145_ms"], 150, delta=8)
            self.assertAlmostEqual(to_ref["p100_ms"], 120, delta=8)
            self.assertAlmostEqual(to_ref["n145_ms"], 175, delta=8)
            self.assertGreater(to_test["p100_uv"], to_ref["p100_uv"] > 0)
            self.assertEqual(entry["counts"]["to_test", "+a"], 60)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            save_results(entries, tmp)
            files = {p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*.*")}
            self.assertTrue({"subjects_overview.png", "group_mean.png", "peaks.csv", "group_peaks.csv",
                             "s1/transitions_by_direction.png"} <= files)
            table = pd.read_csv(Path(tmp) / "peaks.csv")
            self.assertEqual(len(table), 2 * 2 * 5)


if __name__ == "__main__":
    unittest.main()
