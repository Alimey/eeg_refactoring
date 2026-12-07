"""Проверки модели, референса Huang и сохранности исходных данных."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import colour
import numpy as np

from cam16 import (
    ViewingConditions,
    distances,
    white_xyz,
    xyz_to_cam16_ucs,
)
from recalculate import DATA_DIR, HERE, calculate_row, read_xyz, recalculate, sha256


class RecalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "huang_reference", HERE / "reference" / "check_gamut_Huang2015.py"
        )
        cls.reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reference)
        cls.rows = []
        for path in sorted(DATA_DIR.glob("center_*/*/P300_measured_contrasts.csv")):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                cls.rows.extend(csv.DictReader(stream))
        if not cls.rows:
            raise RuntimeError("Нет исходных таблиц для проверки референса")

    def test_known_cam16_centers(self):
        # Независимые значения из исходного журнала предъявления стимулов.
        xyz = [
            [28.45921450151057, 30.0, 32.17522658610272],
            [19.954385964912277, 14.1, 7.173684210526312],
        ]
        expected = [
            [64.48508046017919, -3.255253119307975, -10.813404299215428],
            [48.35431902020366, 24.30010483682427, 8.362473220330195],
        ]
        actual = xyz_to_cam16_ucs(xyz)
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)

    def test_all_coordinates_match_attached_reference_at_background_20(self):
        xyz = np.array([
            read_xyz(row, prefix)
            for row in self.rows for prefix in ("center", "test")
        ])
        expected = self.reference.xyz_to_ucs(xyz, (20.0, 20.0))
        np.testing.assert_allclose(xyz_to_cam16_ucs(xyz), expected, atol=1e-12, rtol=0)
        background_100 = self.reference.xyz_to_ucs(xyz, (20.0, 100.0))
        self.assertGreater(np.max(np.abs(expected - background_100)), 1.0)

    def test_distance_and_forward_power_correction(self):
        first = np.array([[60., 0., 0.], [60., 0., 0.], [60., 0., 0.]])
        second = np.array([[60., 0., 0.], [60., 3., 0.], [63., 4., 0.]])
        raw, corrected = distances(first, second)
        np.testing.assert_allclose(raw, [0., 3., 5.], atol=1e-12)
        np.testing.assert_allclose(corrected, [0., 2.817121013473157, 3.886603302737284],
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(distances(second, first)[0], raw)
        nominal = np.array([3., 6., 9., 12., 15.])
        reference_raw = self.reference.corrected_to_raw(nominal)
        recovered = colour.difference.power_function_Huang2015(
            reference_raw, "CAM16-UCS"
        )
        np.testing.assert_allclose(recovered, nominal, atol=1e-12, rtol=0)

    def test_model_uses_xyz_instead_of_stored_jab(self):
        row = self.rows[0].copy()
        before = calculate_row(row)
        for prefix in ("center", "test"):
            for key in ("Jp", "ap", "bp"):
                row[f"{prefix}_{key}"] = "99999"
        after = calculate_row(row)
        self.assertEqual(before["dE_CAM16_UCS"], after["dE_CAM16_UCS"])
        self.assertEqual(before["dE_CAM16_UCS_Huang2015"],
                         after["dE_CAM16_UCS_Huang2015"])
        self.assertGreater(after["max_abs_Jab_difference_from_stored"], 1000)

    def test_scale_and_invalid_input(self):
        xyz = read_xyz(self.rows[0], "center")
        expected = xyz_to_cam16_ucs(xyz)
        with colour.utilities.domain_range_scale("1"):
            np.testing.assert_allclose(xyz_to_cam16_ucs(xyz), expected)
        for value in ([np.nan, 20, 30], [-1, 20, 30], [20, 30]):
            with self.assertRaises(ValueError):
                xyz_to_cam16_ucs(value)
        with self.assertRaises(ValueError):
            xyz_to_cam16_ucs(xyz, ViewingConditions(Y_b=0))
        np.testing.assert_allclose(white_xyz()[1], 100.0)

    def test_exports_and_input_hashes(self):
        inputs = list(DATA_DIR.glob("center_*/*/P300_measured_contrasts.csv"))
        inputs += list(DATA_DIR.glob("center_*/*/timestamps.json"))
        hashes = {path: sha256(path) for path in inputs}
        with tempfile.TemporaryDirectory() as directory:
            rows, metadata = recalculate(output_dir=directory)
            self.assertEqual(len(rows), len(self.rows))
            self.assertEqual(metadata["parameters"]["Y_b_relative_to_white_100"], 20)
            self.assertEqual(metadata["parameters"]["L_A_cd_m2"], 20)
            self.assertEqual(metadata["rows"], len(rows))
            output = Path(directory) / "contrasts_cam16_huang2015.csv"
            with output.open(newline="") as stream:
                written = list(csv.DictReader(stream))
            self.assertEqual(len(written), len(self.rows))
            for row, source in zip(written, self.rows):
                self.assertEqual(float(row["dE_nominal"]), float(source["dE"]))
            self.assertTrue((Path(directory) / "calculation_metadata.json").is_file())
        self.assertEqual(hashes, {path: sha256(path) for path in inputs})
        with self.assertRaises(ValueError):
            recalculate(output_dir=DATA_DIR / "recalculated")


if __name__ == "__main__":
    unittest.main()
