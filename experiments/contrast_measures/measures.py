"""Контраст яркости и колбочковый контраст условий записи из CIE XYZ центра и теста."""

import math

import pandas as pd

from config import CONTRAST_TABLE
from contrasts import load_subject_contrasts

from contrast_measures.settings import MEASURE_FILES, MEASURE_LABELS, XYZ_TO_LMS


def lms(xyz):
    return [sum(k * v for k, v in zip(row, xyz)) for row in XYZ_TO_LMS]


def luminance_change_pct(center_xyz, test_xyz):
    """Изменение яркости со знаком (Y_test − Y_center) / Y_center, %."""
    return 100 * (test_xyz[1] - center_xyz[1]) / center_xyz[1]


def luminance_contrast_pct(center_xyz, test_xyz):
    """Контраст яркости Вебера |Y_test − Y_center| / Y_center, %."""
    return 100 * abs(test_xyz[1] - center_xyz[1]) / center_xyz[1]


def cone_contrast_pct(center_xyz, test_xyz):
    """Длина вектора колбочкового контраста √((ΔL/L)² + (ΔM/M)² + (ΔS/S)²), %."""
    center, test = lms(center_xyz), lms(test_xyz)
    return 100 * math.sqrt(sum(((t - c) / c) ** 2 for c, t in zip(center, test)))


FUNCTIONS = {"luminance": luminance_contrast_pct, "cone": cone_contrast_pct}
MEASURES = {
    key: dict(function=function, file=MEASURE_FILES[key], label=MEASURE_LABELS[key])
    for key, function in FUNCTIONS.items()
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


def stimulus_luminance(recordings, table_path=CONTRAST_TABLE):
    """Таблица dE и изменения яркости для каждой записи, направления и уровня."""
    table = pd.read_csv(table_path, encoding="utf-8-sig")
    rows = []
    for center, recording in recordings:
        de = load_subject_contrasts(center, recording, table_path=table_path)
        part = table[(table.center_idx == center) & (table.recording == recording)]
        for row in part.itertuples():
            cell = row.direction, float(row.dE_nominal)
            center_xyz = row.center_X, row.center_Y, row.center_Z
            test_xyz = row.test_X, row.test_Y, row.test_Z
            rows.append(dict(center=center, recording=recording, direction=row.direction,
                             nominal_dE=row.dE_nominal, dE=de[cell],
                             center_Y=row.center_Y, test_Y=row.test_Y,
                             luminance_change_pct=luminance_change_pct(center_xyz, test_xyz),
                             luminance_contrast_pct=luminance_contrast_pct(center_xyz, test_xyz)))
    return pd.DataFrame(rows)
