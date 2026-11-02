"""Выбор компоненты не зависит от цветовых меток, знака и масштаба весов."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd
from component_selection import select_component


def selection_epochs():
    rng = np.random.default_rng(102)
    times = np.arange(-50, 201) / 250
    pulse = 3 * np.exp(-0.5 * ((times - .1) / .012) ** 2) - 2 * np.exp(-0.5 * ((times - .165) / .015) ** 2)
    data = rng.normal(size=(80, 3, len(times)))
    data[:, 0] += pulse * 2
    data[:, 1] += pulse * .3
    data[:, 2] = 0
    info = mne.create_info(["O1", "Oz", "O2"], 250, "eeg")
    return mne.EpochsArray(data * 1e-6, info, tmin=-.2, verbose=False,
                           metadata=pd.DataFrame({"dE": np.tile([3, 6], 40)}))


class SelectionTests(unittest.TestCase):
    def test_selects_clear_response_and_rejects_flat_component(self):
        component, table, _ = select_component(selection_epochs(), np.eye(3))
        self.assertEqual(component, 1)
        self.assertFalse(table.iloc[2].eligible)
        self.assertTrue(table.iloc[0].selected)
        self.assertGreater(table.iloc[0].score, table.iloc[1].score)

    def test_invariant_to_independent_filter_scale_and_sign(self):
        epochs = selection_epochs()
        chosen, original, _ = select_component(epochs, np.eye(3))
        second, scaled, _ = select_component(epochs, np.diag([-1000., .002, 7.]))
        self.assertEqual(chosen, second)
        np.testing.assert_allclose(original.score, scaled.score, rtol=1e-10)

    def test_labels_do_not_change_selection(self):
        epochs = selection_epochs()
        original, scores, _ = select_component(epochs, np.eye(3))
        epochs.metadata["dE"] = np.arange(len(epochs))
        chosen, changed, _ = select_component(epochs, np.eye(3))
        self.assertEqual(original, chosen)
        np.testing.assert_array_equal(scores.score.to_numpy(), changed.score.to_numpy())

    def test_manual_override_and_invalid_override(self):
        chosen, scores, _ = select_component(selection_epochs(), np.eye(3), 2)
        self.assertEqual(chosen, 2)
        self.assertEqual(scores.iloc[1].selection_mode, "manual")
        with self.assertRaisesRegex(ValueError, "Недоступная"):
            select_component(selection_epochs(), np.eye(3), 4)

    def test_no_valid_components_does_not_silently_choose_first(self):
        with self.assertRaisesRegex(ValueError, "Автоподбор"):
            select_component(selection_epochs(), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
