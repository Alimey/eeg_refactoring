"""
Строит 4 полотна с 4 графиками на каждом. Каждое полотно — компонента TRCA, каждый график — направление, 
разноцветные линии на графиках — контрасты.

Строит 4 полотна с 4 графиками на каждом зависимостей амплитуды от контраста. Кажый график соответствует ERP
из предыдущего пункта.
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
TARGET_PERSON = 3
SAVE_FIG = False

AMP_START = 70
AMP_END = 180

TRCA_TRAIN_START = 70
TRCA_TRAIN_END = 180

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

def extract_p300_peak(signal_uV, times_ms):
    """
    Извлекает пиковую амплитуду P300 и её латентность с учетом возможного
    переворота знака и ограничением окна поиска для исключения ранних
    компонентов (P100/N200).

    Returns
    -------
    amplitude_uV : float
        Амплитуда пика в окне AMP_START..AMP_END, мкВ.
    latency_ms : float
        Момент этого же пика, мс от стимула.
    """
    # 1. Корректировка инверсии фазы TRCA по среднему значению в окне 300-600 мс
    p300_window_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    mean_val_in_window = np.mean(signal_uV[p300_window_mask])
    oriented_signal = signal_uV * (-1 if mean_val_in_window < 0 else 1)

    # 2. Поиск максимума в окне. Индекс берём в ПОЛНОМ массиве, чтобы им же
    #    можно было адресовать times_ms — вне окна значения давятся до -inf.
    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    peak_idx = int(np.argmax(np.where(search_mask, oriented_signal, -np.inf)))
    return oriented_signal[peak_idx], times_ms[peak_idx]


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

#######################
# Препроцессинг людей #
#######################

subject_folder = DATA_FOLDERS_DICT[TARGET_CENTER][TARGET_PERSON]
all_epochs = person_process(subject_folder)

CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]

# Словари
evokeds_by_direction = {}
evokeds_by_contrast = {}
evokeds_combined = {}

# 1. Разделение по направлениям
for d in DIRECTIONS:
    evokeds_by_direction[d] = all_epochs[f'direction == "{d}"']

# 2. Разделение по контрастам
for c in CONTRASTS:
    evokeds_by_contrast[c] = all_epochs[f"dE == {c}"]

# 3. Разделение по комбинации (Направление + Контраст)
for d in DIRECTIONS:
    for c in CONTRASTS:
        evokeds_combined[(d, c)] = all_epochs[f'direction == "{d}" and dE == {c}'].copy().crop(tmin=AMP_START / 1000.0, tmax=AMP_END / 1000.0)

for c in CONTRASTS:
    for d in DIRECTIONS:
        print(f"""(dir_{d}, dE_{c}): {len(all_epochs[f'dE == {c} and direction == "{d}"'])} эпох""")


########
# TRCA #
########

# 1. Обучение TRCA на ВСЕХ эпохах человека в окне P300
train_epochs = all_epochs.copy().crop(
    tmin=TRCA_TRAIN_START / 1000.0, 
    tmax=TRCA_TRAIN_END / 1000.0
)
W, eigenvals, S, Q_reg = trca_fit(epochs_data=train_epochs.get_data())

# Берём веса первых 4 компонентов
N_COMPONENTS = 4
W_top = W[:, :N_COMPONENTS]

# 2. Проекция всех исходных эпох (-0.2..0.8 с) на 4 компонента TRCA
full_data = all_epochs.get_data()  # shape: (n_trials, n_channels, n_times)
vchans = trca_project_trials(full_data, W_top)  # list из N_COMPONENTS элементов, каждый shape: (n_trials, n_times)

# 3. Переводим время в миллисекунды
times = all_epochs.times * 1000

########
# PLOT #
########

# Создаем директорию для сохранения результатов, если включено сохранение
if SAVE_FIG:
    save_dir = Path("test_results") / f"center_{TARGET_CENTER}_{subject_folder}"
    save_dir.mkdir(parents=True, exist_ok=True)

# Строим по 1 полотну (Figure) на каждый из 4 компонентов TRCA
for comp_idx in range(N_COMPONENTS):
    # Создаем виртуальный MNE-объект для текущей компоненты
    info_vc = mne.create_info(
        ch_names=[f"TRCA_Comp_{comp_idx + 1}"], 
        sfreq=all_epochs.info["sfreq"], 
        ch_types=["eeg"]
    )
    epochs_vc = mne.EpochsArray(
        data=vchans[comp_idx][:, np.newaxis, :], 
        info=info_vc, 
        tmin=all_epochs.tmin, 
        metadata=all_epochs.metadata,
        verbose=False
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
        valid_contrasts = []

        for c in CONTRASTS:
            # Выборка эпох под текущее направление и контраст
            sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
            n_trials = len(sub_epochs)

            if n_trials > 0:
                # Усреднение внутри группы
                evoked = sub_epochs.average()
                data_uV = evoked.data[0] * 1e6  # перевод В в мкВ

                ax.plot(
                    times, 
                    data_uV, 
                    linewidth=1.8, 
                    label=f"dE = {c} (N = {n_trials})"
                )

                # Вычисление P300 с защитой от инверсии знака и раних пиков
                p300_amp, p300_lat = extract_p300_peak(data_uV, times)
                p300_amplitudes.append(p300_amp)
                p300_latencies.append(p300_lat)
                valid_contrasts.append(c)

        # Оформление ERP подграфика.
        # Окно обучения TRCA шире окна поиска пика и включает его, поэтому
        # рисуются оба: сначала внешнее, поверх — вложенное.
        ax.axvspan(
            TRCA_TRAIN_START, TRCA_TRAIN_END,
            color="tab:blue", alpha=0.10,
            label=f"TRCA train: {TRCA_TRAIN_START}–{TRCA_TRAIN_END} ms",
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
        ax.set_ylabel("Amplitude (µV)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8)

        # Оформление подграфика амплитуды
        ax_p300.plot(valid_contrasts, p300_amplitudes, marker='o', color='crimson', linewidth=2)
        ax_p300.set_title(f"P300 Amplitude — Direction: {d}")
        ax_p300.set_xlabel("Contrast (dE)")
        ax_p300.set_ylabel("P300 Peak Amplitude (µV)")
        ax_p300.set_xticks(CONTRASTS)
        ax_p300.grid(True, linestyle=":", alpha=0.6)

        # Оформление подграфика латентности. Границы окна поиска показаны явно:
        # если точки ложатся на них, пик упёрся в край окна и значение не пиковое.
        ax_lat.plot(valid_contrasts, p300_latencies, marker='o', color='tab:blue', linewidth=2)
        ax_lat.axhline(AMP_START, color="black", linestyle="--", alpha=0.35)
        ax_lat.axhline(AMP_END, color="black", linestyle="--", alpha=0.35)
        ax_lat.set_title(f"P300 Latency — Direction: {d}")
        ax_lat.set_xlabel("Contrast (dE)")
        ax_lat.set_ylabel("P300 Peak Latency (ms)")
        ax_lat.set_xticks(CONTRASTS)
        ax_lat.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"TRCA Component {comp_idx + 1} ERP — Subject: {subject_folder}", 
        fontsize=14, 
        fontweight="bold"
    )
    fig.tight_layout()

    fig_p300.suptitle(
        f"TRCA Component {comp_idx + 1} P300 Peak vs Contrast — Subject: {subject_folder}", 
        fontsize=14, 
        fontweight="bold"
    )
    fig_p300.tight_layout()

    fig_lat.suptitle(
        f"TRCA Component {comp_idx + 1} P300 Latency vs Contrast — Subject: {subject_folder}",
        fontsize=14,
        fontweight="bold"
    )
    fig_lat.tight_layout()

    # Сохраняем, если флаг SAVE_FIG установлен в True
    if SAVE_FIG:
        dirs_str = "_".join([d.replace("+", "pos_").replace("-", "neg_") for d in DIRECTIONS])
        
        file_name = f"trca_comp_{comp_idx + 1}_dirs_{dirs_str}.png"
        save_path = save_dir / file_name
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        
        file_name_p300 = f"trca_comp_{comp_idx + 1}_p300_dirs_{dirs_str}.png"
        save_path_p300 = save_dir / file_name_p300
        fig_p300.savefig(save_path_p300, dpi=300, bbox_inches="tight")

        file_name_lat = f"trca_comp_{comp_idx + 1}_latency_dirs_{dirs_str}.png"
        save_path_lat = save_dir / file_name_lat
        fig_lat.savefig(save_path_lat, dpi=300, bbox_inches="tight")

        print(f"Сохранены графики для компоненты {comp_idx + 1}")

    # Отображаем графики в интерактивном окне
    plt.show()