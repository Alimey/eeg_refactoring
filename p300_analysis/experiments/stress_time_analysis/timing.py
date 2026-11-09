"""Время Reference + Test по JSON, без пауз ввода ответа."""

import numpy as np


def condition_timing(events, keys, mode):
    if mode not in ("to_test", "to_reference", "both"):
        raise ValueError(f"Неизвестный режим переходов: {mode}")
    cycles = {key: [] for key in keys}
    for i, event in enumerate(events):
        key = event.get("direction"), event.get("dE")
        if event.get("type") != "Test" or key not in cycles or i == 0:
            continue
        if events[i - 1].get("type") != "Reference":
            continue
        durations = [events[j].get("actual_duration_ms") for j in (i - 1, i)]
        if not all(isinstance(d, (int, float)) and np.isfinite(d) and d > 0 for d in durations):
            raise ValueError(f"JSON: нет положительного actual_duration_ms у пары с Test #{i}")
        cycles[key].append(sum(durations) / 1000.)
    result = {}
    for key, values in cycles.items():
        if not values:
            raise ValueError(f"Нет полных пар Reference–Test с длительностями для {key}")
        period = float(np.mean(values))
        result[key] = dict(cycle_s=period, seconds_per_epoch=period / (2 if mode == "both" else 1),
                           timing_cycles=len(values))
    return result
