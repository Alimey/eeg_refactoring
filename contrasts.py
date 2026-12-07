"""Пересчитанные dE для условий отдельной записи."""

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


def load_subject_contrasts(center, recording, table_path=CONTRAST_TABLE,
                           column=CONTRAST_COLUMN, data_dir=BASE_DATA_DIR):
    """Загружает dE по центру, записи, направлению и исходной метке."""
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
        required = {"center_idx", "recording", "direction", "dE_nominal",
                    "source_file", column}
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"В {table_path} нет столбцов: {sorted(missing_columns)}")
        for row in reader:
            if int(row["center_idx"]) != center or row["recording"] != recording:
                continue
            if row["source_file"] != source:
                raise ValueError(f"В таблице dE неверный источник для {source}")
            key = row["direction"], float(row["dE_nominal"])
            value = float(row[column])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Некорректный dE для {source}, условие {key}")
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
