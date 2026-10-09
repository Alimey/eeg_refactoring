"""BDF/JSON: фильтрация, синхронизация и создание эпох."""

import json
import mne
import numpy as np
import pandas as pd
from event_filtering import filter_bad_json_events
from config import (
    ALIGN_MAX_ISI_ERR_MS,
    BASE_DATA_DIR,
    FILE_NAMES,
)


def fit_clock(eeg_t, pc_t):
    eeg_t = np.asarray(eeg_t, dtype=float)
    pc_t = np.asarray(pc_t, dtype=float)

    x = eeg_t - eeg_t[0]
    y = pc_t - pc_t[0]

    slope, local_intercept = np.polyfit(x, y, 1)
    predicted = pc_t[0] + slope * x + local_intercept

    return predicted


def align_events_to_json(events_base, sfreq, stim_timestamps):
    """
    Выравнивает поток EEG-триггеров с потоком стимулов из JSON.

    Разбираются оба перекоса:
      * триггеров БОЛЬШЕ — в записи есть лишние импульсы по краям (прогрев,
        тестовый триггер до старта). Обрезается поток EEG.
      * триггеров МЕНЬШЕ — регистратор запущен позже старта программы или
        остановлен до её конца. Обрезается поток JSON.

    Сдвиг ищется по совпадению последовательностей межстимульных интервалов.
    Работает до применения keep_mask.

    Returns
    -------
    events_base : np.ndarray
        Триггеры, обрезанные до длины использованного куска JSON.
    json_slice : slice
        Какой диапазон стимулов JSON соответствует этим триггерам.
    """
    n_json = len(stim_timestamps)
    n_eeg = len(events_base)

    if n_eeg < 2 or n_json < 2:
        raise ValueError("Для синхронизации нужны как минимум два стимула и два триггера")
    if sfreq <= 0 or not np.isfinite(sfreq):
        raise ValueError("Некорректная частота дискретизации")
    if not np.isfinite(stim_timestamps).all() or np.any(np.diff(stim_timestamps) <= 0):
        raise ValueError("Времена стимулов должны быть конечными и строго возрастающими")
    if np.any(np.diff(events_base[:, 0]) <= 0):
        raise ValueError("Триггеры должны идти в строго возрастающем порядке")
    if n_eeg == n_json:
        err = np.max(np.abs(np.diff(events_base[:, 0] / sfreq * 1000) - np.diff(stim_timestamps)))
        _check_align_err(float(err))
        return events_base, slice(0, n_json)

    eeg_ms = events_base[:, 0] / float(sfreq) * 1000.0
    ts = np.asarray(stim_timestamps, dtype=float)

    if n_eeg > n_json:
        d_json = np.diff(ts)
        best_offset, best_err = 0, np.inf
        for offset in range(n_eeg - n_json + 1):
            err = float(np.median(np.abs(np.diff(eeg_ms[offset:offset + n_json]) - d_json)))
            if err < best_err:
                best_err, best_offset = err, offset

        print(
            f"[align] триггеров {n_eeg}, стимулов в JSON {n_json}: "
            f"отброшено триггеров {best_offset} в начале / "
            f"{n_eeg - n_json - best_offset} в конце, "
            f"медианная невязка ISI = {best_err:.2f} мс"
        )
        _check_align_err(float(np.max(np.abs(np.diff(eeg_ms[best_offset:best_offset + n_json]) - d_json))))
        return events_base[best_offset:best_offset + n_json], slice(0, n_json)

    d_eeg = np.diff(eeg_ms)
    best_offset, best_err = 0, np.inf
    for offset in range(n_json - n_eeg + 1):
        err = float(np.median(np.abs(d_eeg - np.diff(ts[offset:offset + n_eeg]))))
        if err < best_err:
            best_err, best_offset = err, offset

    print(
        f"[align] триггеров {n_eeg}, стимулов в JSON {n_json}: "
        f"без триггеров осталось {best_offset} стимулов в начале / "
        f"{n_json - n_eeg - best_offset} в конце (запись начата позже / оборвана раньше), "
        f"медианная невязка ISI = {best_err:.2f} мс"
    )
    _check_align_err(float(np.max(np.abs(d_eeg - np.diff(ts[best_offset:best_offset + n_eeg])))))
    return events_base, slice(best_offset, best_offset + n_eeg)


def _check_align_err(best_err):
    """Общая проверка качества найденного выравнивания."""
    if not np.isfinite(best_err) or best_err > ALIGN_MAX_ISI_ERR_MS:
        raise ValueError(
            "Не удалось выровнять триггеры обрезкой по краям "
            f"(невязка {best_err:.1f} мс). Вероятно, пропуск/лишний триггер "
            "в середине записи."
        )


def person_process(center, folder_name):
    """Обработка данных от 1 человека"""

    input_folder = BASE_DATA_DIR / f"center_{center}" / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")

    raw.filter(0.5, 70.0)
    raw.notch_filter([50, 100, 150])

    with open(timestamps_path, "r", encoding="utf-8") as f:
        timestamps_json = json.load(f)

    # Применяем фильтрацию некорректных событий JSON
    filtered_timestamps_json, keep_mask = filter_bad_json_events(timestamps_json)

    all_events = mne.events_from_annotations(raw)
    events_base = all_events[0][all_events[0][:, 2] == 1]

    # Выравнивание триггеров с ПОЛНЫМ списком стимулов JSON (до keep_mask)
    all_stim_timestamps = [
        e["timestamp"] for e in timestamps_json
        if e.get("type") in ("Reference", "Test")
    ]
    events_base, json_slice = align_events_to_json(
        events_base, raw.info["sfreq"], all_stim_timestamps
    )

    # JSON-сторона обрезается тем же срезом, что и триггеры: keep_mask задан
    # относительно ПОЛНОГО массива стимулов, а filtered_timestamps_json — только
    # относительно сохранённых, поэтому отбор идёт по позициям сохранённых стимулов.
    kept_indices = np.flatnonzero(keep_mask)
    in_range = (kept_indices >= json_slice.start) & (kept_indices < json_slice.stop)
    timestamps = pd.DataFrame(
        [rec for rec, ok in zip(filtered_timestamps_json, in_range) if ok]
    )
    keep_mask = keep_mask[json_slice]

    # Фильтруем EEG-события той же маской для сохранения соответствия 1:1
    events = events_base[keep_mask]

    print(f'events: {len(events)}, timestamps: {len(timestamps)}')

    if len(events) < 2:
        raise ValueError("После очистки осталось меньше двух стимулов")
    eeg_events_time = (events[:, 0] - raw.first_samp) / raw.info["sfreq"] * 1000
    pc_timestamps = timestamps["timestamp"].to_numpy(dtype=float)
    predicted_pc_t = fit_clock(eeg_events_time, pc_timestamps)
    # Порядок уже установлен синхронизацией и общей маской: ближайший сосед
    # мог повторно назначать один JSON-стимул нескольким EEG-событиям.
    matched = np.abs(pc_timestamps - predicted_pc_t) < 50.0
    if not matched.all():
        print(f"ВНИМАНИЕ: {np.count_nonzero(~matched)} событий с невязкой >= 50 мс")
    df_meta = pd.DataFrame({
        "direction": timestamps["direction"].to_numpy(),
        "dE": timestamps["dE"].to_numpy(),
        "eeg_time_ms": eeg_events_time,
    })
    df_meta.loc[~matched, ["direction", "dE"]] = [None, np.nan]

    all_epochs = mne.Epochs(
        raw,
        events=events,
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0),
        metadata=df_meta,
        preload=True,
        picks="eeg",
    )

    return all_epochs
