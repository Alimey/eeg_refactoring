"""SNR группового ERP после усреднения N эпох у каждого человека."""

import hashlib

import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
from peaks import detect_subject_peak_pair
from epoch_count_analysis.analysis import sample_averages, summarize_snr


def analyze_group(records, settings):
    records = sorted(records, key=lambda record: record["recording"])
    if len(records) < 2:
        raise ValueError("Для группового ERP нужны минимум два испытуемых")
    if len({record["recording"] for record in records}) != len(records):
        raise ValueError("Один испытуемый не должен учитываться в группе дважды")
    if len({record["center"] for record in records}) != 1:
        raise ValueError("Цветовые центры анализируются отдельно")
    times = records[0]["times"]
    signs = []
    for record in records:
        if record["times"].shape != times.shape or not np.allclose(record["times"], times, rtol=0, atol=1e-9):
            raise ValueError(f"Разная временная сетка эпох: {record['recording']}")
        # Единая полярность выбранной компоненты — как в основном VEP-анализе.
        try:
            sign, _, _ = detect_subject_peak_pair(record["mean_erp"] * 1e6, times)
        except RuntimeError as error:
            raise ValueError(f"Не удалось согласовать полярность {record['recording']}: {error}") from error
        signs.append(sign)
    center, count = records[0]["center"], len(records)
    rows = []
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            key = direction, nominal
            if any(key not in record["signals"] for record in records):
                missing = ", ".join(record["recording"] for record in records if key not in record["signals"])
                print(f"  Группа: пропуск {direction}, метка dE={nominal:g} — нет эпох у {missing}", flush=True)
                continue
            available = [len(record["signals"][key]) for record in records]
            limiting = ", ".join(record["recording"] for record, n in zip(records, available) if n == min(available))
            ns = sorted({n for n in settings.n_values if n <= min(available)})
            if not ns:
                print(f"  Группа: нет точек {direction}, метка dE={nominal:g} — "
                      f"у {limiting} только {min(available)} эпох, нужно хотя бы {min(settings.n_values)}", flush=True)
                continue
            print(f"  Групповой SNR: {direction}, метка dE={nominal:g}, {count} человек; "
                  f"N до {max(ns)} — минимум {min(available)} эпох у {limiting}", flush=True)
            averages = {n: np.zeros((settings.repeats, len(times))) for n in ns}
            for record, sign in zip(records, signs):
                digest = hashlib.sha256(f"group/{center}/{record['recording']}/{direction}/{nominal:g}".encode()).digest()
                seed = np.random.SeedSequence([settings.seed, *np.frombuffer(digest[:16], dtype="<u4").tolist()])
                for n, average in sample_averages(record["signals"][key], ns, settings, np.random.default_rng(seed)):
                    averages[n] += sign * average / count
            for n in ns:
                rows.append({"scope": "group_erp", "center": center, "direction": direction,
                             "dE_nominal": nominal,
                             "dE": float(np.mean([record["contrasts"][key] for record in records])),
                             "n": n, "n_subjects": count, "total_epochs": n * count,
                             "min_available_epochs_per_subject": min(available),
                             "recordings": ";".join(record["recording"] for record in records),
                             "polarities": ";".join(f"{sign:+.0f}" for sign in signs),
                             **summarize_snr(averages[n], times, settings)})
    return pd.DataFrame(rows)
