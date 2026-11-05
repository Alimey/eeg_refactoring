"""Пересчёт сохранённых CIE XYZ без изменения исходных CSV/JSON."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import colour
import numpy as np

from cam16 import (
    CONDITIONS,
    ViewingConditions,
    distances,
    parameters,
    xyz_to_cam02_ucs_for_comparison,
    xyz_to_cam16_ucs,
)


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
OUTPUT_DIR = HERE / "tables"
ARCHIVE_SHA256 = "5fa76f37509b5c6b50d3f6baaf5be2310d991969edef46b38e045fd7599e5940"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_xyz(row, prefix):
    # Y_tri — Y в тристимульных координатах, не цветность y.
    return np.array(
        [float(row[f"{prefix}_{key}"]) for key in ("X", "Y_tri", "Z")]
    )


def calculate_row(row):
    center_xyz = read_xyz(row, "center")
    test_xyz = read_xyz(row, "test")
    nominal = float(row["dE"])
    if not np.isfinite(nominal) or nominal < 0:
        raise ValueError("Исходная метка dE должна быть конечной и неотрицательной")
    center_jab = xyz_to_cam16_ucs(center_xyz)
    test_jab = xyz_to_cam16_ucs(test_xyz)
    raw, corrected = distances(center_jab, test_jab)

    background_100 = ViewingConditions(L_A=CONDITIONS.L_A, Y_b=100.0)
    raw_background_100, _ = distances(
        xyz_to_cam16_ucs(center_xyz, background_100),
        xyz_to_cam16_ucs(test_xyz, background_100),
    )
    raw_cam02 = np.linalg.norm(
        xyz_to_cam02_ucs_for_comparison(test_xyz)
        - xyz_to_cam02_ucs_for_comparison(center_xyz)
    )
    stored_keys = [
        f"{prefix}_{key}"
        for prefix in ("center", "test") for key in ("Jp", "ap", "bp")
    ]
    stored_error = None
    if all(key in row for key in stored_keys):
        stored = np.array([float(row[key]) for key in stored_keys])
        if not np.all(np.isfinite(stored)):
            raise ValueError("Сохранённые J'a'b' содержат неконечные значения")
        stored_error = float(
            np.max(np.abs(stored - np.concatenate([center_jab, test_jab])))
        )

    result = {
        "center_idx": int(row["center_idx"]),
        "direction": row["direction"],
        "dE_nominal": nominal,
    }
    for prefix, xyz, jab in (
        ("center", center_xyz, center_jab), ("test", test_xyz, test_jab)
    ):
        result.update(zip(
            (f"{prefix}_{key}" for key in ("X", "Y", "Z")), map(float, xyz)
        ))
        result.update(zip(
            (f"{prefix}_{key}_CAM16" for key in ("Jp", "ap", "bp")), map(float, jab)
        ))
    result.update({
        "dE_CAM16_UCS": float(raw),
        "dE_CAM16_UCS_Huang2015": float(corrected),
        "dE_CAM16_UCS_Yb100_comparison": float(raw_background_100),
        "dE_CAM02_UCS_Yb20_comparison": float(raw_cam02),
        "max_abs_Jab_difference_from_stored": stored_error,
        "dE_CAM16_minus_nominal": float(raw) - nominal,
    })
    if not all(np.isfinite(v) for v in result.values() if isinstance(v, float)):
        raise ValueError("Пересчёт дал неконечные значения")
    return result


def recalculate(data_dir=DATA_DIR, output_dir=OUTPUT_DIR):
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == data_dir or data_dir in output_dir.parents:
        raise ValueError("Выходная папка должна находиться вне исходной папки данных")
    files = sorted(data_dir.glob("center_*/*/P300_measured_contrasts.csv"))
    if not files:
        raise FileNotFoundError(f"Нет P300_measured_contrasts.csv в {data_dir}")
    results, sources = [], []
    for path in files:
        relative = path.relative_to(data_dir).as_posix()
        initial_hash = sha256(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Пустая таблица: {relative}")
        seen = set()
        for number, row in enumerate(rows, 2):
            try:
                calculated = calculate_row(row)
                key = calculated["direction"], calculated["dE_nominal"]
                if key in seen:
                    raise ValueError(f"Повтор условия {key}")
                seen.add(key)
                if path.parent.parent.name != f"center_{calculated['center_idx']}":
                    raise ValueError("center_idx не совпадает с папкой записи")
            except (KeyError, ValueError) as error:
                raise ValueError(f"{relative}, строка {number}: {error}") from error
            results.append({
                "source_file": relative,
                "recording": path.parent.name,
                **calculated,
            })
        if sha256(path) != initial_hash:
            raise RuntimeError(f"Исходная таблица изменилась во время чтения: {relative}")
        sources.append({"path": relative, "sha256": initial_hash, "rows": len(rows)})

    metadata = {
        "parameters": parameters(),
        "versions": {"colour-science": colour.__version__, "numpy": np.__version__},
        "input_source": "CIE XYZ columns from P300_measured_contrasts.csv",
        "source_files": sources,
        "recordings": len(files),
        "rows": len(results),
        "reference": {
            "archive": "python_dE_Huang2015.zip",
            "archive_sha256": ARCHIVE_SHA256,
            "conversion_function": "reference.check_gamut_Huang2015.xyz_to_ucs",
            "correction_function": "reference.check_gamut_Huang2015.raw_to_corrected",
            "viewing_conditions": "reference.check_gamut_Huang2015.CONDITIONS['VC_PROGRAM']",
            "files": {
                path.name: sha256(path)
                for path in sorted((HERE / "reference").glob("*.py"))
            },
        },
        "implementation_sha256": {
            name: sha256(HERE / name) for name in ("cam16.py", "recalculate.py")
        },
        "notes": [
            "Recalculation does not overwrite original CSV/JSON or EEG epochs.",
            "Existing nominal labels are retained as dE_nominal.",
            "Huang correction is applied forward to distances of existing colours.",
            "CAM02 and Y_b=100 columns are diagnostic comparisons only.",
            "CAM16 conversion and Huang correction call the supplied reference "
            "functions directly, using its VC_PROGRAM (L_A=20, Y_b=20).",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "contrasts_cam16_huang2015.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "calculation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return results, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    rows, metadata = recalculate(args.data_dir, args.output_dir)
    print(f"Пересчитано записей: {metadata['recordings']}, условий: {len(rows)}")
    print(f"Условия: L_A={CONDITIONS.L_A:g} кд/м², Y_b={CONDITIONS.Y_b:g}, D50 10°, Average")
    print("Huang 2015: dE_corrected = 1.41 * dE_CAM16_UCS ** 0.63")
    print(f"Таблицы: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
