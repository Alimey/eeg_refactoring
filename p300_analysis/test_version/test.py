"""
Групповой анализ. Эпохи для пары (направление, контраст) собираются от ВСЕХ людей
в одну кучу и усредняются.

Строит 3 полотна по 4 графика (направления):
  * ERP от времени, разноцветные линии — контрасты;
  * амплитуда пика от контраста;
  * латентность пика от контраста.

TRCA обучается ОТДЕЛЬНО на каждом человеке (у людей разные наборы каналов), окно
обучения и номер компоненты задаются для каждого человека в SUBJECT_CONFIG.
Выбранная компонента приводится к общему знаку и масштабу — иначе при усреднении
по людям компоненты гасят друг друга.
"""


import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
from mne_icalabel import label_components
import matplotlib.pyplot as plt

from utils.trca import trca_fit, trca_project_trials

from clock_sync import fit_clock
from event_filtering import filter_bad_json_events


#####################
# Параметры скрипта #
#####################

TARGET_CENTER = 0
TARGET_PERSONS = None  # None = все люди центра, либо список индексов, напр. [0, 1, 3]
SAVE_FIG = True

# Окно поиска пика. Применяется к УЖЕ объединённому среднему, поэтому общее.
AMP_START = 120
AMP_END = 270

# Значения по умолчанию для тех, кого нет в SUBJECT_CONFIG
DEFAULT_TRCA_TRAIN = (100, 600)  # окно обучения TRCA, мс
DEFAULT_COMPONENT = 1            # номер компоненты TRCA, нумерация с 1

# Настройки для каждого человека. Можно задавать частично: пропущенный ключ
# берётся из DEFAULT_*.
#   trca_train : (начало, конец) окна обучения TRCA в мс
#   component  : номер компоненты TRCA (1 = первая, с наибольшим собственным
#                числом), эпохи которой уходят в общий пул
SUBJECT_CONFIG = {
    '2026_07_24':   {'trca_train': (100, 600), 'component': 1},
    '2026_07_31_1': {'trca_train': (50, 270), 'component': 2},
    '2026_07_31_2': {'trca_train': (50, 270), 'component': 1},
    '2026_08_06_1': {'trca_train': (50, 270), 'component': 1},
    '2026_08_06_2': {'trca_train': (50, 270), 'component': 1},
}

# Кресты погрешности на графиках от контраста. Пик ищется на каждом трайле
# группы (со знаком, зафиксированным по среднему), дальше:
#   "sd"  — std этого массива, разброс между трайлами;
#   "sem" — та же std, делённая на sqrt(N), точность самой средней оценки.
ERRORBAR_MODE = "sd"

# Знак компоненты TRCA произволен: у одного человека пик может выйти вверх,
# у другого вниз. Перед объединением знак фиксируется по среднему в этом окне.
ORIENT_START = AMP_START
ORIENT_END = AMP_END

# Масштаб компоненты TRCA тоже произволен и у разных людей отличается в разы.
# При True компонента каждого человека делится на СКО своего среднего ERP, и
# амплитуда получается в условных единицах (сопоставимых между людьми).
# При False остаются микровольты, но люди с большим разбросом перевесят остальных.
NORMALIZE_PER_SUBJECT = True

# Не ронять весь групповой прогон из-за одной битой записи
SKIP_FAILED_SUBJECTS = True

# Порог невязки при выравнивании EEG-триггеров и JSON-стимулов, мс.
# Это медиана |dISI|, то есть уровень джиттера предъявления, а не рассинхрон:
# у корректного выравнивания он ~9 мс, у неверного сдвига ~130 мс.
ALIGN_MAX_ISI_ERR_MS = 25.0

# Старые названия электродов -> схема standard_1020 (нужно для монтажа и топокарт)
OLD_TO_NEW_CHANNELS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

BASE_DATA_DIR = Path(f'data/center_{TARGET_CENTER}')

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]

# Имена каналов вместо индексов
ZONES = {
    'Frontal Pole': ['Fp1', 'Fp2', 'Fpz'],
    'Frontal': ['F3', 'F4', 'Fz', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz'],
    'Temporal': ['T7', 'T8', 'P7', 'P8', 'TP9', 'TP10'],
    'Central': ['C3', 'C4', 'C1', 'C2', 'CP1', 'CP2'],
    'Parietal': ['P3', 'P4', 'Pz', 'P1', 'P2', 'CP3', 'CP4', 'CPz', 'PO3', 'PO4'],
    'Occipital': ['O1', 'Oz', 'O2']
}

CHANNEL_SETS = [
    [],
    ZONES['Occipital'],
    ZONES['Occipital'] + ZONES['Parietal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'] + ZONES['Frontal Pole']
]

BAD_CHANNELS = {
    '2026_07_24': [],
    '2026_07_31_1': ['C4'],
    '2026_07_31_2': [],
    '2026_08_06_1': [],
    '2026_08_06_2': [],
}

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}


###################
# Вспомогательное #
###################

def subject_settings(folder_name):
    """
    Настройки конкретного человека: окно обучения TRCA и номер компоненты.
    Отсутствующие ключи берутся из DEFAULT_*, поэтому в SUBJECT_CONFIG можно
    переопределять что-то одно.
    """
    cfg = SUBJECT_CONFIG.get(folder_name, {})
    train_window = tuple(cfg.get("trca_train", DEFAULT_TRCA_TRAIN))
    component = int(cfg.get("component", DEFAULT_COMPONENT))

    if len(train_window) != 2 or train_window[0] >= train_window[1]:
        raise ValueError(
            f"{folder_name}: некорректное окно обучения TRCA {train_window}"
        )
    if component < 1:
        raise ValueError(
            f"{folder_name}: компоненты нумеруются с 1, получено {component}"
        )
    return train_window, component


def orientation_sign(signal, times_ms):
    """
    Знак компоненты по среднему в окне поиска: +1 или -1.

    Считается ОДИН раз по среднему группы, после чего этим же знаком меряются
    отдельные трайлы. Если давать каждому трайлу определять знак самому, на шуме
    он будет прыгать случайно и все амплитуды уедут в плюс.
    """
    window_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    return -1.0 if np.mean(signal[window_mask]) < 0 else 1.0


def extract_p300_peak(signal, times_ms, sign=None):
    """
    Извлекает пиковую амплитуду P300 и её латентность с учетом возможного
    переворота знака и ограничением окна поиска для исключения ранних
    компонентов (P100/N200).

    Parameters
    ----------
    sign : float or None
        Если None, знак определяется по самому signal. Для измерений на
        отдельных трайлах сюда передаётся знак, посчитанный по среднему группы.

    Returns
    -------
    amplitude : float
        Амплитуда пика в окне AMP_START..AMP_END (мкВ либо у.е., см.
        NORMALIZE_PER_SUBJECT).
    latency_ms : float
        Момент этого же пика, мс от стимула.
    """
    # 1. Корректировка инверсии фазы TRCA
    if sign is None:
        sign = orientation_sign(signal, times_ms)
    oriented_signal = signal * sign

    # 2. Поиск максимума в окне. Индекс берём в ПОЛНОМ массиве, чтобы им же
    #    можно было адресовать times_ms — вне окна значения давятся до -inf.
    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    peak_idx = int(np.argmax(np.where(search_mask, oriented_signal, -np.inf)))
    return oriented_signal[peak_idx], times_ms[peak_idx]


def trialwise_spread(trials, times_ms, sign):
    """
    Разброс амплитуды и латентности по отдельным трайлам группы.

    Пик ищется на КАЖДОМ трайле с общим знаком sign, затем берётся std
    получившихся массивов (см. ERRORBAR_MODE).

    Returns
    -------
    amp_err, lat_err : float
        Полудлины усов для амплитуды и латентности.
    """
    per_trial = np.array(
        [extract_p300_peak(trial, times_ms, sign=sign) for trial in trials]
    )
    amp_std = float(per_trial[:, 0].std(ddof=1)) if len(per_trial) > 1 else 0.0
    lat_std = float(per_trial[:, 1].std(ddof=1)) if len(per_trial) > 1 else 0.0

    if ERRORBAR_MODE == "sem":
        denom = np.sqrt(len(per_trial))
        return amp_std / denom, lat_std / denom
    return amp_std, lat_std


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

    if n_eeg == n_json:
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
        _check_align_err(best_err)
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
    _check_align_err(best_err)
    return events_base, slice(best_offset, best_offset + n_eeg)


def _check_align_err(best_err):
    """Общая проверка качества найденного выравнивания."""
    if best_err > ALIGN_MAX_ISI_ERR_MS:
        raise ValueError(
            "Не удалось выровнять триггеры обрезкой по краям "
            f"(невязка {best_err:.1f} мс). Вероятно, пропуск/лишний триггер "
            "в середине записи."
        )


###################
# Загрузка данных #
###################

def person_process(folder_name):
    """Обработка данных от 1 человека с помощью ICA"""

    input_folder = BASE_DATA_DIR / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.rename_channels(
        {old: new for old, new in OLD_TO_NEW_CHANNELS.items() if old in raw.ch_names}
    )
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

    eeg_events_time = raw.times[events[:, 0]] * 1000
    predicted_pc_t = fit_clock(eeg_events_time, timestamps["timestamp"].values)

    matched_dir = []
    matched_dE = []
    max_diff_ms = 50.0

    for t_pred in predicted_pc_t:
        diffs = np.abs(timestamps["timestamp"].values - t_pred)
        best_idx = np.argmin(diffs)

        if diffs[best_idx] < max_diff_ms:
            matched_dir.append(timestamps.iloc[best_idx]["direction"])
            matched_dE.append(timestamps.iloc[best_idx]["dE"])
        else:
            matched_dir.append(None)
            matched_dE.append(np.nan)

    df_meta = pd.DataFrame(
        {
            "direction": matched_dir,
            "dE": matched_dE,
            "eeg_time_ms": eeg_events_time,
        }
    )

    all_epochs = mne.Epochs(
        raw,
        events=events,
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0),
        metadata=df_meta,
        preload=True,
    )

    return all_epochs


def subject_component(folder_name, train_window, component):
    """
    Загружает одного человека, обучает на нём TRCA в окне train_window и
    возвращает эпохи, спроецированные на ОДНУ выбранную компоненту.

    Компонента приводится к виду, пригодному для объединения между людьми:
    знак фиксируется по среднему в окне ORIENT_START..ORIENT_END, масштаб
    (опционально) — по СКО среднего ERP этого человека.

    Returns
    -------
    times_ms : np.ndarray, shape (n_times,)
    trials : np.ndarray, shape (n_trials, n_times)
    metadata : pd.DataFrame с колонками direction / dE
    """
    all_epochs = person_process(folder_name)

    times_ms = all_epochs.times * 1000.0
    metadata = all_epochs.metadata.reset_index(drop=True)

    # 1. Обучение TRCA на ВСЕХ эпохах человека в ЕГО СОБСТВЕННОМ окне
    train_epochs = all_epochs.copy().crop(
        tmin=train_window[0] / 1000.0,
        tmax=train_window[1] / 1000.0
    )
    W, eigenvals, S, Q_reg = trca_fit(epochs_data=train_epochs.get_data())

    comp_idx = component - 1
    if comp_idx >= W.shape[1]:
        raise ValueError(
            f"{folder_name}: запрошена компонента {component}, "
            f"а TRCA дала только {W.shape[1]}"
        )

    # 2. Проекция всех исходных эпох (-0.2..0.8 с) на выбранную компоненту
    trials = trca_project_trials(all_epochs.get_data(), W[:, [comp_idx]])[0]
    trials = np.asarray(trials, dtype=float) * 1e6  # В -> мкВ

    # 3. Приведение к общему знаку и масштабу
    orient_mask = (times_ms >= ORIENT_START) & (times_ms <= ORIENT_END)
    grand_average = trials.mean(axis=0)
    if grand_average[orient_mask].mean() < 0:
        trials = -trials
        grand_average = -grand_average

    if NORMALIZE_PER_SUBJECT:
        scale = float(grand_average.std())
        if scale > 0:
            trials = trials / scale

    return times_ms, trials, metadata


#############################
# Сбор эпох по всем людям   #
#############################

if TARGET_PERSONS is None:
    subject_folders = list(DATA_FOLDERS_DICT[TARGET_CENTER])
else:
    subject_folders = [DATA_FOLDERS_DICT[TARGET_CENTER][i] for i in TARGET_PERSONS]

# (направление, контраст) -> список массивов (n_trials, n_times) по людям
pooled = {(d, c): [] for d in DIRECTIONS for c in CONTRASTS}

times = None
used_subjects = []  # (папка, окно обучения, компонента, число эпох)

for folder_name in subject_folders:
    train_window, component = subject_settings(folder_name)
    print(
        f"\n=== {folder_name} | TRCA {train_window[0]}–{train_window[1]} мс, "
        f"компонента {component} ==="
    )
    try:
        subj_times, trials, metadata = subject_component(
            folder_name, train_window, component
        )
    except Exception as exc:
        if not SKIP_FAILED_SUBJECTS:
            raise
        print(f"ПРОПУЩЕН {folder_name}: {type(exc).__name__}: {exc}")
        continue

    if times is None:
        times = subj_times
    elif len(subj_times) != len(times) or not np.allclose(subj_times, times):
        raise ValueError(
            f"У {folder_name} другая временная сетка эпох "
            f"({len(subj_times)} отсчётов против {len(times)}) — объединять нельзя."
        )

    direction_values = metadata["direction"].values
    dE_values = metadata["dE"].values

    n_used = 0
    for d in DIRECTIONS:
        for c in CONTRASTS:
            sel = (direction_values == d) & (dE_values == c)
            if sel.any():
                pooled[(d, c)].append(trials[sel])
                n_used += int(sel.sum())

    used_subjects.append((folder_name, train_window, component, n_used))

if not used_subjects:
    raise RuntimeError("Ни один человек не обработался — объединять нечего.")

# Склейка списков в единые массивы эпох
pooled_epochs = {}
pooled_n_subjects = {}
for key, chunks in pooled.items():
    if chunks:
        pooled_epochs[key] = np.concatenate(chunks, axis=0)
        pooled_n_subjects[key] = len(chunks)
    else:
        pooled_epochs[key] = np.empty((0, len(times)))
        pooled_n_subjects[key] = 0

AMP_UNITS = "a.u." if NORMALIZE_PER_SUBJECT else "µV"

print(f"\nСостав группы ({len(used_subjects)} чел.):")
for folder_name, train_window, component, n_used in used_subjects:
    print(
        f"  {folder_name:<14} компонента {component}, "
        f"TRCA {train_window[0]}–{train_window[1]} мс, {n_used} эпох"
    )

print("\nЭпох в объединённых группах:")
for c in CONTRASTS:
    for d in DIRECTIONS:
        print(
            f"  (dir_{d}, dE_{c}): {len(pooled_epochs[(d, c)])} эпох "
            f"от {pooled_n_subjects[(d, c)]} чел."
        )

# Окна обучения у людей могут различаться — на ERP показываем их объединение
train_starts = [w[0] for _, w, _, _ in used_subjects]
train_ends = [w[1] for _, w, _, _ in used_subjects]
TRAIN_SPAN = (min(train_starts), max(train_ends))
TRAIN_SPAN_IS_COMMON = len(set(zip(train_starts, train_ends))) == 1


########
# PLOT #
########

# Создаем директорию для сохранения результатов, если включено сохранение
if SAVE_FIG:
    save_dir = Path("test_results") / f"center_{TARGET_CENTER}_group_{len(used_subjects)}subj"
    save_dir.mkdir(parents=True, exist_ok=True)

group_title = f"Group of {len(used_subjects)} — center {TARGET_CENTER}"
composition = " | ".join(
    f"{folder_name}: c{component}, {w[0]}–{w[1]} ms"
    for folder_name, w, component, _ in used_subjects
)

# Полотно 2х2 для ERP сигналов по 4 направлениям
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

# Отдельное полотно для графиков зависимости амплитуды P300 от контраста
fig_p300, axes_p300 = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes_p300 = axes_p300.flatten()

# Отдельное полотно для графиков зависимости латентности P300 от контраста
fig_lat, axes_lat = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes_lat = axes_lat.flatten()

for d_idx, d in enumerate(DIRECTIONS):
    ax = axes[d_idx]
    ax_p300 = axes_p300[d_idx]
    ax_lat = axes_lat[d_idx]

    p300_amplitudes = []
    p300_latencies = []
    p300_amp_errors = []
    p300_lat_errors = []
    valid_contrasts = []

    for c in CONTRASTS:
        # Эпохи этой пары, собранные от всех людей в одну кучу
        trials = pooled_epochs[(d, c)]
        n_trials = len(trials)
        n_subj = pooled_n_subjects[(d, c)]

        if n_trials > 0:
            # Усреднение внутри группы
            data = trials.mean(axis=0)

            ax.plot(
                times,
                data,
                linewidth=1.8,
                label=f"dE = {c} (N = {n_trials}, {n_subj} subj)"
            )

            # Вычисление P300 с защитой от инверсии знака и раних пиков.
            # Знак берётся по среднему и переиспользуется для отдельных трайлов.
            sign = orientation_sign(data, times)
            p300_amp, p300_lat = extract_p300_peak(data, times, sign=sign)
            amp_err, lat_err = trialwise_spread(trials, times, sign)

            p300_amplitudes.append(p300_amp)
            p300_latencies.append(p300_lat)
            p300_amp_errors.append(amp_err)
            p300_lat_errors.append(lat_err)
            valid_contrasts.append(c)

    # Оформление ERP подграфика.
    # Окно обучения TRCA у разных людей может быть своим, поэтому рисуется их
    # объединение; окно поиска пика общее и рисуется поверх.
    ax.axvspan(
        TRAIN_SPAN[0], TRAIN_SPAN[1],
        color="tab:blue", alpha=0.10,
        label=(
            f"TRCA train: {TRAIN_SPAN[0]}–{TRAIN_SPAN[1]} ms"
            if TRAIN_SPAN_IS_COMMON
            else f"TRCA train (union): {TRAIN_SPAN[0]}–{TRAIN_SPAN[1]} ms"
        ),
    )
    ax.axvspan(
        AMP_START, AMP_END,
        color="crimson", alpha=0.12,
        label=f"Peak search: {AMP_START}–{AMP_END} ms",
    )
    ax.axhline(0, color="black", linestyle="--", alpha=0.4)
    ax.axvline(0, color="black", linestyle="--", alpha=0.4)

    ax.set_title(f"Direction: {d}")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(f"Amplitude ({AMP_UNITS})")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8)

    # Оформление подграфика амплитуды
    ax_p300.errorbar(
        valid_contrasts, p300_amplitudes, yerr=p300_amp_errors,
        marker='o', color='crimson', linewidth=2,
        capsize=4, elinewidth=1.2, capthick=1.2,
    )
    ax_p300.set_title(f"P300 Amplitude — Direction: {d}")
    ax_p300.set_xlabel("Contrast (dE)")
    ax_p300.set_ylabel(f"P300 Peak Amplitude ({AMP_UNITS})")
    ax_p300.set_xticks(CONTRASTS)
    ax_p300.grid(True, linestyle=":", alpha=0.6)

    # Оформление подграфика латентности. Границы окна поиска показаны явно:
    # если точки ложатся на них, пик упёрся в край окна и значение не пиковое.
    ax_lat.errorbar(
        valid_contrasts, p300_latencies, yerr=p300_lat_errors,
        marker='o', color='tab:blue', linewidth=2,
        capsize=4, elinewidth=1.2, capthick=1.2,
    )
    ax_lat.axhline(AMP_START, color="black", linestyle="--", alpha=0.35)
    ax_lat.axhline(AMP_END, color="black", linestyle="--", alpha=0.35)
    ax_lat.set_title(f"P300 Latency — Direction: {d}")
    ax_lat.set_xlabel("Contrast (dE)")
    ax_lat.set_ylabel("P300 Peak Latency (ms)")
    ax_lat.set_xticks(CONTRASTS)
    ax_lat.grid(True, linestyle=":", alpha=0.6)

for figure, heading in (
    (fig, f"TRCA Group ERP — {group_title}"),
    (fig_p300, f"TRCA Group P300 Peak vs Contrast — {group_title}"),
    (fig_lat, f"TRCA Group P300 Latency vs Contrast — {group_title}"),
):
    figure.suptitle(heading, fontsize=14, fontweight="bold")
    # Состав группы подписывается прямо на картинке: чья компонента и какое
    # окно обучения пошли в усреднение
    figure.text(0.5, 0.952, composition, ha="center", va="top", fontsize=7.5, color="0.35")
    figure.tight_layout(rect=[0, 0, 1, 0.94])

# Сохраняем, если флаг SAVE_FIG установлен в True
if SAVE_FIG:
    dirs_str = "_".join([d.replace("+", "pos_").replace("-", "neg_") for d in DIRECTIONS])

    fig.savefig(save_dir / f"trca_group_erp_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")
    fig_p300.savefig(save_dir / f"trca_group_p300_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")
    fig_lat.savefig(save_dir / f"trca_group_latency_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")

    print(f"\nГрафики сохранены в {save_dir}")

# Отображаем графики в интерактивном окне
plt.show()