"""Проверки размерности ICA и рейтинга затылочной альфы."""

import unittest

import mne
import numpy as np

from p300_analysis.experiments.alpha_phase.alpha import fit_alpha_ica, rank_alpha_components


def synthetic_raw(rank):
    rng = np.random.default_rng(42)
    montage = mne.channels.make_standard_montage("standard_1020")
    names = ["O1", "O2", "C3", "Cz", "C4", "Fp1", *montage.ch_names[3:21]]
    names = list(dict.fromkeys(names))[:24]
    info = mne.create_info(names, 128, "eeg")
    data = rng.normal(size=(len(names), rank)) @ rng.laplace(size=(rank, 4096)) * 1e-6
    raw = mne.io.RawArray(data, info, verbose=False).set_montage(montage)
    return raw.filter(2, 40, verbose=False)


class AlphaIcaTests(unittest.TestCase):
    def test_selects_exactly_twenty_components(self):
        raw = synthetic_raw(22)
        ica = fit_alpha_ica(raw)
        self.assertEqual(ica.n_components_, 20)
        self.assertTrue(np.isfinite(ica.get_sources(raw).get_data()).all())

    def test_reports_when_there_are_fewer_than_twenty_stable_components(self):
        with self.assertRaisesRegex(ValueError, "PCA-компонент: 19;.*20"):
            fit_alpha_ica(synthetic_raw(19))

    def test_ranking_rewards_both_alpha_peak_and_occipital_localization(self):
        names = ["O1", "O2", "Cz", "Fz"]
        freqs = np.arange(20)
        # 0: затылочный и с пиком; 1: затылочный без пика;
        # 2: ещё более выраженный пик, но центральная топография.
        maps = np.array([[2, 2, 0.1], [-2, 2, 0.1], [1, 0, 3], [0, 0, 0]])
        power = np.ones((3, len(freqs)))
        power[[0, 2], 10] = [8, 100]
        ranked = rank_alpha_components(names, maps, freqs, power)
        self.assertEqual(ranked["ica_index"].tolist(), [0, 2, 1])
        self.assertEqual(ranked["rank"].tolist(), [1, 2, 3])
        self.assertEqual(ranked.iloc[0]["peak_hz"], 10)
        np.testing.assert_allclose(
            ranked["alpha_score"],
            rank_alpha_components(names, -10 * maps, freqs, 3 * power)["alpha_score"],
        )


if __name__ == "__main__":
    unittest.main()
