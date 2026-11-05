"""Контраст яркости и колбочковый контраст условий записи из CIE XYZ центра и теста."""

import math

import pandas as pd

from config import CONTRAST_TABLE
from contrasts import load_subject_contrasts

# Колбочковые фундаменталы Smith & Pokorny (1975) из CIE XYZ, строки L, M, S.
# Колбочковый контраст не зависит от масштаба строк.
XYZ_TO_LMS = (
    (0.15514, 0.54312, -0.03286),
    (-0.15514, 0.45684, 0.03286),
    (0.0, 0.0, 0.00801),
)


def lms(xyz):
    return [sum(k * v for k, v in zip(row, xyz)) for row in XYZ_TO_LMS]


def luminance_contrast_pct(center_xyz, test_xyz):
    """Контраст яркости Вебера |Y_test − Y_center| / Y_center, %."""
    return 100 * abs(test_xyz[1] - center_xyz[1]) / center_xyz[1]


def cone_contrast_pct(center_xyz, test_xyz):
    """Длина вектора колбочкового контраста √((ΔL/L)² + (ΔM/M)² + (ΔS/S)²), %."""
    center, test = lms(center_xyz), lms(test_xyz)
    return 100 * math.sqrt(sum(((t - c) / c) ** 2 for c, t in zip(center, test)))


MEASURES = {
    "luminance": dict(function=luminance_contrast_pct, file="vs_luminance",
                      label="Luminance contrast |ΔY|/Y (%)"),
    "cone": dict(function=cone_contrast_pct, file="vs_cone_contrast",
                 label="Cone contrast √(ΔL²/L²+ΔM²/M²+ΔS²/S²) (%)"),
}


def load_subject_measures(center, recording, table_path=CONTRAST_TABLE):
    """{мера: {(направление, исходная метка): значение}} для одной записи."""
    # Та же проверка полноты и актуальности таблицы пересчёта, что в основном анализе.
    expected = load_subject_contrasts(center, recording, table_path=table_path)
    table = pd.read_csv(table_path, encoding="utf-8-sig")
    rows = table[(table.center_idx == center) & (table.recording == recording)]
    values = {key: {} for key in MEASURES}
    for row in rows.itertuples():
        cell = row.direction, float(row.dE_nominal)
        center_xyz = row.center_X, row.center_Y, row.center_Z
        test_xyz = row.test_X, row.test_Y, row.test_Z
        for key, measure in MEASURES.items():
            values[key][cell] = measure["function"](center_xyz, test_xyz)
    for key, cells in values.items():
        if cells.keys() != expected.keys():
            raise ValueError(f"{key}: условия {center}/{recording} не совпадают с таблицей dE")
    return values
