"""Взаимно однозначное сопоставление EEG и JSON с пропусками внутри записи."""

from dataclasses import dataclass

import numpy as np

from config import ALIGN_MAX_ISI_ERR_MS


MATCH_TOLERANCE_MS = 50.0
MIN_MATCH_FRACTION = 0.95
MAX_CLOCK_RATE_ERROR = 0.01


@dataclass
class Alignment:
    eeg_indices: np.ndarray
    json_indices: np.ndarray
    residual_ms: np.ndarray
    clock_rate: float


def _nearest_pairs(eeg, timestamps, rate, offset):
    predicted = rate * eeg + offset
    right = np.searchsorted(timestamps, predicted).clip(0, len(timestamps) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(
        abs(predicted - timestamps[left]) < abs(predicted - timestamps[right]),
        left, right,
    )
    error = abs(predicted - timestamps[indices])
    eeg_indices = np.flatnonzero(error < MATCH_TOLERANCE_MS)
    # При дублированных триггерах оставляем ближайший к времени JSON.
    order = eeg_indices[np.argsort(error[eeg_indices], kind="stable")]
    _, first = np.unique(indices[order], return_index=True)
    eeg_indices = np.sort(order[first])
    return eeg_indices, indices[eeg_indices]


def _fit(eeg, timestamps, eeg_indices, json_indices):
    return np.polyfit(eeg[eeg_indices], timestamps[json_indices], 1)


def _clock_candidates(eeg, timestamps):
    count = min(len(eeg), len(timestamps))
    indices = np.arange(count)
    for start_eeg, start_json in ((0, 0), (len(eeg) - count, len(timestamps) - count)):
        yield _fit(eeg, timestamps, indices + start_eeg, indices + start_json)

    width = min(16, count - 1)
    windows = np.lib.stride_tricks.sliding_window_view(np.diff(timestamps), width)
    anchors = []
    starts = np.unique(np.linspace(
        0, len(eeg) - width - 1, min(24, len(eeg) - width), dtype=int,
    ))
    for start in starts:
        intervals = np.diff(eeg[start:start + width + 1])
        errors = np.median(abs(windows - intervals), axis=1)
        for index in np.argsort(errors, kind="stable")[:2]:
            if errors[index] <= ALIGN_MAX_ISI_ERR_MS:
                anchors.append((start + width // 2, int(index) + width // 2))

    # Разнесённые участки задают сдвиг и скорость часов независимо от пропусков.
    for position, (i, j) in enumerate(anchors):
        for k, m in anchors[position + 1:]:
            if abs(eeg[k] - eeg[i]) < 0.1 * np.ptp(eeg):
                continue
            rate = (timestamps[m] - timestamps[j]) / (eeg[k] - eeg[i])
            if abs(rate - 1.0) <= MAX_CLOCK_RATE_ERROR:
                yield rate, timestamps[j] - rate * eeg[i]


def match_event_times(eeg_ms, json_ms):
    """Находит пары с ошибкой <50 мс; пропуски допустимы в любом месте.

    Часы связаны линейно. В области перекрытия должно сопоставиться не менее
    95% событий каждого потока; также покрывается 95% более короткого потока.
    Неоднозначное сопоставление и несогласованные записи вызывают ValueError.
    """
    eeg = np.asarray(eeg_ms, dtype=float)
    timestamps = np.asarray(json_ms, dtype=float)
    for values in (eeg, timestamps):
        if (values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all()
                or np.any(np.diff(values) <= 0)):
            raise ValueError("Для синхронизации нужны минимум три возрастающих конечных времени.")
    eeg = eeg - eeg[0]
    timestamps = timestamps - timestamps[0]

    sample = np.unique(np.linspace(0, len(eeg) - 1, min(256, len(eeg)), dtype=int))
    candidates = [
        model for model in _clock_candidates(eeg, timestamps)
        if abs(model[0] - 1.0) <= MAX_CLOCK_RATE_ERROR
    ]
    scores = [len(_nearest_pairs(eeg[sample], timestamps, *model)[0]) for model in candidates]
    selected = []
    signatures = set()
    for index in np.argsort(scores, kind="stable")[::-1]:
        pairs = _nearest_pairs(eeg[sample], timestamps, *candidates[index])
        signature = tuple(zip(*pairs))
        if signature not in signatures:
            signatures.add(signature)
            selected.append(index)
        if len(selected) == 8:
            break
    finalists = []
    for index in selected:
        model = candidates[index]
        for _ in range(6):
            eeg_indices, json_indices = _nearest_pairs(eeg, timestamps, *model)
            if len(eeg_indices) < 3:
                break
            updated = _fit(eeg, timestamps, eeg_indices, json_indices)
            if abs(updated[0] - 1.0) > MAX_CLOCK_RATE_ERROR:
                break
            model = updated
        eeg_indices, json_indices = _nearest_pairs(eeg, timestamps, *model)
        if len(eeg_indices) < 3:
            continue
        residual = model[0] * eeg[eeg_indices] + model[1] - timestamps[json_indices]
        finalists.append((eeg_indices, json_indices, residual, model))

    if not finalists:
        raise ValueError("Не удалось найти согласованные участки EEG и JSON для синхронизации.")
    finalists.sort(key=lambda item: (-len(item[0]), np.median(abs(item[2]))))
    eeg_indices, json_indices, residual, (rate, offset) = finalists[0]
    predicted = rate * eeg + offset
    eeg_overlap = np.count_nonzero(
        (predicted >= -MATCH_TOLERANCE_MS)
        & (predicted <= timestamps[-1] + MATCH_TOLERANCE_MS)
    )
    json_overlap = np.count_nonzero(
        (timestamps >= predicted[0] - MATCH_TOLERANCE_MS)
        & (timestamps <= predicted[-1] + MATCH_TOLERANCE_MS)
    )
    required = max(min(len(eeg), len(timestamps)), eeg_overlap, json_overlap)
    if len(eeg_indices) < MIN_MATCH_FRACTION * required:
        raise ValueError(
            f"Ненадёжная синхронизация EEG–JSON: сопоставлено {len(eeg_indices)} / "
            f"{required} событий в сравниваемой области при допуске "
            f"{MATCH_TOLERANCE_MS:g} мс (нужно не менее {MIN_MATCH_FRACTION:.0%}). "
            "Проверьте соответствие BDF и JSON, пропуски и скачки часов."
        )
    for other_eeg, other_json, _, _ in finalists[1:]:
        if len(other_eeg) != len(eeg_indices):
            continue
        common, best_positions, other_positions = np.intersect1d(
            eeg_indices, other_eeg, return_indices=True,
        )
        if len(common) and np.any(json_indices[best_positions] != other_json[other_positions]):
            raise ValueError("Неоднозначная синхронизация EEG–JSON: несколько равноправных соответствий.")
    if np.any(np.diff(json_indices) <= 0):
        raise ValueError("Синхронизация EEG–JSON нарушает порядок событий.")
    return Alignment(eeg_indices, json_indices, residual, float(rate))
