"""Подключение пересчитанных dE к графикам и статистике."""

import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from config import CONTRASTS, CONTRAST_TABLE, DIRECTIONS
from contrasts import cone_contrast_pct, load_subject_contrasts, luminance_contrast_pct
from group_analysis import subject_contrast, subject_value
import plotting


class ContrastTests(unittest.TestCase):
    def copy_table(self, directory):
        path = Path(directory) / CONTRAST_TABLE.name
        shutil.copyfile(CONTRAST_TABLE, path)
        shutil.copyfile(
            CONTRAST_TABLE.with_name("calculation_metadata.json"),
            path.with_name("calculation_metadata.json"),
        )
        return path

    def write_rows(self, path, rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_luminance_and_cone_contrast(self):
        center = dict(center_X=28.459215, center_Y=30.0, center_Z=32.175227)
        self.assertAlmostEqual(cone_contrast_pct(dict(center, test_X=28.459215,
                                                      test_Y=30.0, test_Z=32.175227)), 0.)
        # Равномерное масштабирование XYZ даёт одинаковый контраст всех колбочек.
        scaled = dict(center, test_X=28.459215 * 1.1, test_Y=33.0, test_Z=32.175227 * 1.1)
        self.assertAlmostEqual(luminance_contrast_pct(scaled), 10.)
        self.assertAlmostEqual(cone_contrast_pct(scaled), 10. * np.sqrt(3))
        luminance = load_subject_contrasts(1, "2026_08_03", column="luminance_contrast_pct")
        cone = load_subject_contrasts(1, "2026_08_03", column="cone_contrast_pct")
        for direction in DIRECTIONS:
            values = [cone[(direction, c)] for c in CONTRASTS]
            self.assertTrue(np.all(np.diff(values) > 0))
        self.assertLess(luminance[("+b", 15)], luminance[("+a", 15)])

    def test_lookup_uses_center_recording_direction_and_level(self):
        gray = load_subject_contrasts(0, "2026_07_24")
        red = load_subject_contrasts(1, "2026_08_03")
        raw = load_subject_contrasts(
            0, "2026_07_24", column="dE_CAM16_UCS"
        )
        self.assertAlmostEqual(raw[("+a", 3)], 3., places=5)
        self.assertLess(gray[("+a", 3)], raw[("+a", 3)])
        with tempfile.TemporaryDirectory() as directory:
            path = self.copy_table(directory)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                if row["direction"] == "+a" and float(row["dE_nominal"]) == 3:
                    if row["recording"] == "2026_07_24":
                        row["dE_CAM16_UCS_Huang2015"] = gray[("+a", 3)] + 0.25
                    elif row["recording"] == "2026_08_03":
                        row["dE_CAM16_UCS_Huang2015"] = red[("+a", 3)] + 10
            self.write_rows(path, rows)
            actual_gray = load_subject_contrasts(0, "2026_07_24", table_path=path)
            actual_red = load_subject_contrasts(1, "2026_08_03", table_path=path)
        self.assertEqual(actual_gray[("+a", 3)], gray[("+a", 3)] + 0.25)
        self.assertEqual(actual_red[("+a", 3)], red[("+a", 3)] + 10)
        self.assertEqual(actual_gray[("+b", 3)], gray[("+b", 3)])
        self.assertEqual(actual_red[("+a", 6)], red[("+a", 6)])

    def test_missing_or_stale_conditions_fail_without_nominal_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.copy_table(directory)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.write_rows(path, rows[1:])
            with self.assertRaisesRegex(ValueError, "нет условий"):
                load_subject_contrasts(0, "2026_07_24", table_path=path)
            self.write_rows(path, rows)
            metadata_path = path.with_name("calculation_metadata.json")
            metadata = json.loads(metadata_path.read_text())
            metadata["source_files"][0]["sha256"] = "0" * 64
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "таблица цветов изменилась"):
                load_subject_contrasts(0, "2026_07_24", table_path=path)

    def test_source_hash_accepts_lf_and_crlf_but_rejects_changed_coordinates(self):
        from config import BASE_DATA_DIR

        with tempfile.TemporaryDirectory() as directory:
            table = self.copy_table(directory)
            metadata_path = table.with_name("calculation_metadata.json")
            metadata = json.loads(metadata_path.read_text())
            data_dir = Path(directory) / "data"
            for source in metadata["source_files"]:
                relative = Path(source["path"])
                destination = data_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                lf = (BASE_DATA_DIR / relative).read_bytes().replace(b"\r\n", b"\n")
                crlf = lf.replace(b"\n", b"\r\n")
                center = int(relative.parts[0].removeprefix("center_"))
                recording = relative.parts[1]
                expected = load_subject_contrasts(center, recording)
                for recorded_bytes in (lf, crlf):
                    source["sha256"] = hashlib.sha256(recorded_bytes).hexdigest()
                    metadata_path.write_text(json.dumps(metadata))
                    for local_bytes in (lf, crlf):
                        destination.write_bytes(local_bytes)
                        actual = load_subject_contrasts(
                            center, recording, table_path=table, data_dir=data_dir
                        )
                        self.assertEqual(actual, expected)
                        rows = list(csv.DictReader(io.StringIO(local_bytes.decode())))
                        rows[0]["test_X"] = str(float(rows[0]["test_X"]) + 0.1)
                        self.write_rows(destination, rows)
                        with self.assertRaisesRegex(ValueError, "таблица цветов изменилась"):
                            load_subject_contrasts(
                                center, recording, table_path=table, data_dir=data_dir
                            )

    def test_pooled_contrast_uses_same_directions_as_measure(self):
        record = {
            "amp": {("+a", 3): 1., ("-a", 3): 3., ("+b", 3): np.nan},
            "neg_amp": {("+b", 3): -4.},
            "contrast": {
                ("+a", 3): 2., ("-a", 3): 4.,
                ("+b", 3): 100., ("-b", 3): 200.,
            },
        }
        self.assertEqual(subject_value(record, "amp", None, 3), 2.)
        self.assertEqual(subject_contrast(record, "amp", None, 3), 3.)
        self.assertEqual(subject_contrast(record, "amp", "+a", 3), 2.)
        self.assertEqual(subject_contrast(record, "neg_amp", None, 3), 100.)
        self.assertTrue(np.isnan(subject_contrast(record, "amp", None, 6)))

    def test_plots_and_statistics_use_recalculated_x(self):
        records = []
        for i in range(2):
            records.append({
                "label": f"subject_{i}",
                "amp": {
                    (direction, nominal): (nominal / 3) ** 2 + i + index
                    for index, direction in enumerate(DIRECTIONS) for nominal in CONTRASTS
                },
                "contrast": {
                    (direction, nominal): 1.41 * nominal ** 0.63 + 0.2 * i + 0.03 * index
                    for index, direction in enumerate(DIRECTIONS) for nominal in CONTRASTS
                },
            })
        records[0]["amp"][("+a", 3)] = np.nan
        for poster in (False, True):
            with patch.object(plotting, "POSTER_MODE", poster):
                plotting.apply_plot_style()
                for panels in (DIRECTIONS, [None]):
                    with patch.object(
                        plotting, "fit_and_annotate", wraps=plotting.fit_and_annotate
                    ) as fits, contextlib.redirect_stdout(io.StringIO()):
                        fig = plotting.plot_group_measure(
                            records, "amp", "Normalized amplitude",
                            "P100 Amplitude — 2 subjects", plotting.AMP_COLOR,
                            "Mean ± SD", panels=panels,
                        )
                    fig.canvas.draw()
                    for ax, direction, fit_call in zip(fig.axes, panels, fits.call_args_list):
                        pairs = [
                            (subject_contrast(rec, "amp", direction, nominal), value)
                            for rec in records for nominal in CONTRASTS
                            if not np.isnan(
                                value := subject_value(rec, "amp", direction, nominal)
                            )
                        ]
                        expected_x, expected_y = map(np.array, zip(*pairs))
                        np.testing.assert_equal(fit_call.args[1], expected_x)
                        np.testing.assert_equal(fit_call.args[2], expected_y)
                        fit = stats.linregress(expected_x, expected_y)
                        rho, pvalue = stats.spearmanr(expected_x, expected_y)
                        annotation = next(
                            text for text in ax.texts if "Spearman" in text.get_text()
                        )
                        self.assertIn(f"Pearson r = {fit.rvalue:+.2f}", annotation.get_text())
                        self.assertIn(
                            f"Spearman ρ = {rho:+.2f} (p = {pvalue:.3g})",
                            annotation.get_text(),
                        )
                        expected_group_x, expected_group_y = [], []
                        for nominal in CONTRASTS:
                            group = [
                                (subject_contrast(rec, "amp", direction, nominal), value)
                                for rec in records
                                if not np.isnan(
                                    value := subject_value(rec, "amp", direction, nominal)
                                )
                            ]
                            expected_group_x.append(np.mean([xy[0] for xy in group]))
                            expected_group_y.append(np.mean([xy[1] for xy in group]))
                        mean_line = ax.containers[0].lines[0]
                        np.testing.assert_equal(mean_line.get_xdata(), expected_group_x)
                        np.testing.assert_equal(mean_line.get_ydata(), expected_group_y)
                        np.testing.assert_equal(ax.get_xticks(), expected_group_x)
                        for tick, value in zip(ax.get_xticklabels(), expected_group_x):
                            self.assertEqual(tick.get_text(), f"{value:.1f}")
                        self.assertLess(ax.get_xlim()[1], 10)
                        fit_line = next(line for line in ax.lines if line.get_linestyle() == "--")
                        np.testing.assert_allclose(
                            fit_line.get_ydata(),
                            fit.slope * fit_line.get_xdata() + fit.intercept,
                        )
                    self.assertEqual(fig._supxlabel.get_text(), "Colour difference ΔE")
                    renderer = fig.canvas.get_renderer()
                    outside = [
                        fig._supxlabel, fig._supylabel, fig._suptitle, fig.legends[0],
                        *[text for ax in fig.axes for text in ax.texts
                          if "Spearman" in text.get_text()],
                    ]
                    boxes = [text.get_window_extent(renderer) for text in outside]
                    for ax in fig.axes:
                        for tick in ax.get_xticklabels():
                            box = tick.get_window_extent(renderer)
                            self.assertGreaterEqual(box.x0, 0)
                            self.assertLessEqual(box.x1, fig.bbox.x1)
                            self.assertGreaterEqual(box.y0, 0)
                            self.assertLessEqual(box.y1, fig.bbox.y1)
                    for i, box in enumerate(boxes):
                        self.assertGreaterEqual(box.x0, 0)
                        self.assertGreaterEqual(box.y0, 0)
                        self.assertLessEqual(box.x1, fig.bbox.x1)
                        self.assertLessEqual(box.y1, fig.bbox.y1)
                        for other in boxes[i + 1:]:
                            self.assertFalse(box.overlaps(other))
                        for ax in fig.axes:
                            self.assertFalse(box.overlaps(ax.bbox))
                    plt.close(fig)


if __name__ == "__main__":
    unittest.main()
