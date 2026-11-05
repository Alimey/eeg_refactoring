"""Пересчитанные dE и другие меры контраста для условий отдельной записи."""

import csv
import hashlib
import json
import math
from pathlib import Path

from config import (
    BASE_DATA_DIR,
    CONTRAST_COLUMN,
    CONTRAST_TABLE,
    CONTRASTS,
    DIRECTIONS,
)

# Колбочковые фундаменталы Smith & Pokorny (1975) из CIE XYZ, строки L, M, S.
# Колбочковый контраст не зависит от масштаба строк.
XYZ_TO_LMS = (
    (0.15514, 0.54312, -0.03286),
    (-0.15514, 0.45684, 0.03286),
    (0.0, 0.0, 0.00801),
)
XYZ_COLUMNS = ("X", "Y", "Z")


def _xyz(row, prefix):
    return [float(row[f"{prefix}_{name}"]) for name in XYZ_COLUMNS]


def _lms(xyz):
    return [sum(k * v for k, v in zip(coefficients, xyz)) for coefficients in XYZ_TO_LMS]


def luminance_contrast_pct(row):
    """Контраст яркости Вебера |Y_test − Y_center| / Y_center, %."""
    center, test = float(row["center_Y"]), float(row["test_Y"])
    return 100 * abs(test - center) / center


def cone_contrast_pct(row):
    """Длина вектора колбочкового контраста sqrt(ΔL²/L² + ΔM²/M² + ΔS²/S²), %."""
    center, test = _lms(_xyz(row, "center")), _lms(_xyz(row, "test"))
    return 100 * math.sqrt(sum(((t - c) / c) ** 2 for c, t in zip(center, test)))


# Величины, вычисляемые из CIE XYZ центра и теста в таблице пересчёта.
DERIVED_COLUMNS = {
    "luminance_contrast_pct": (luminance_contrast_pct, {"center_Y", "test_Y"}),
    "cone_contrast_pct": (
        cone_contrast_pct,
        {f"{prefix}_{name}" for prefix in ("center", "test") for name in XYZ_COLUMNS},
    ),
}


def load_subject_contrasts(center, recording, table_path=CONTRAST_TABLE,
                           column=CONTRAST_COLUMN, data_dir=BASE_DATA_DIR):
    """Загружает dE (или другую меру контраста) по центру, записи, направлению и метке."""
    table_path = Path(table_path)
    command = "python experiments/de_recalculation/recalculate.py"
    if not table_path.is_file():
        raise FileNotFoundError(
            f"Нет таблицы пересчитанных dE: {table_path}. Выполните {command}"
        )
    source = f"center_{center}/{recording}/P300_measured_contrasts.csv"
    values = {}
    with table_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        derived, derived_columns = DERIVED_COLUMNS.get(column, (None, {column}))
        required = {"center_idx", "recording", "direction", "dE_nominal",
                    "source_file"} | derived_columns
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"В {table_path} нет столбцов: {sorted(missing_columns)}")
        for row in reader:
            if int(row["center_idx"]) != center or row["recording"] != recording:
                continue
            if row["source_file"] != source:
                raise ValueError(f"В таблице dE неверный источник для {source}")
            key = row["direction"], float(row["dE_nominal"])
            value = derived(row) if derived else float(row[column])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Некорректный {column} для {source}, условие {key}")
            if key in values:
                raise ValueError(f"Повтор условия {key} в таблице dE для {source}")
            values[key] = value
    missing = {
        (direction, nominal) for direction in DIRECTIONS for nominal in CONTRASTS
    } - values.keys()
    if missing:
        raise ValueError(
            f"В таблице dE нет условий для {source}: {sorted(missing)}. "
            f"Выполните {command}"
        )

    metadata_path = table_path.with_name("calculation_metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Нет параметров пересчёта: {metadata_path}. Выполните {command}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_hashes = {
        item["path"]: item["sha256"] for item in metadata["source_files"]
    }
    source_path = Path(data_dir) / source
    if not source_path.is_file():
        raise FileNotFoundError(f"Нет исходной таблицы цветов: {source_path}")
    # Git на Windows может заменить LF на CRLF без изменения данных CSV.
    source_bytes = source_path.read_bytes()
    lf_bytes = source_bytes.replace(b"\r\n", b"\n")
    equivalent_hashes = {
        hashlib.sha256(content).hexdigest()
        for content in (source_bytes, lf_bytes, lf_bytes.replace(b"\n", b"\r\n"))
    }
    if expected_hashes.get(source) not in equivalent_hashes:
        raise ValueError(
            f"Исходная таблица цветов изменилась: {source}. Выполните {command}"
        )
    return values
