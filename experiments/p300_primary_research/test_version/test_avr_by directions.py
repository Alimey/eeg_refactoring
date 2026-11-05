"""
Строит 4 полотна с одним графиком на каждом. Каждое полотно — компонента TRCA, график — усредненное по направлением ERP,
разноцветные линии — контрасты.

Строит 4 графика зависимостей амплитуд от контраста, в соответствие с предыдущими графиками.
Строит 4 графика зависимостей латентности от контраста, в соответствие с предыдущими графиками.
"""


import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from utils.trca import trca_fit, trca_project_trials
from clock_sync import fit_clock
from event_filtering import filter_bad_json_events


#####################
# Параметры скрипта #
#####################

TARGET_CENTER = 0
TARGET_PERSON = 4
SAVE_FIG = False

# Номера компонент TRCA для построения и сохранения графиков (нумерация с 1 до 4)
COMPONENTS_TO_PLOT = [3]

AMP_START = 150
AMP_END = 300

TRCA_TRAIN_START = 0
TRCA_TRAIN_END = 350

# Окно, по которому один раз определяется знак TRCA-компоненты
ORIENT_START = AMP_START
ORIENT_END = AMP_END

# Проверка качества выравнивания EEG-триггеров и JSON-стимулов.
# Медиана невязки для этого не годится: если триггеры пропали в середине записи,
# половина последовательности разъезжается, а медиана остаётся низкой. Поэтому
# критерий — ДОЛЯ интервалов, вышедших за допуск.
ALIGN_MAX_ISI_ERR_MS = 50.0      # допуск на один межстимульный интервал
ALIGN_MAX_BAD_FRACTION = 0.05    # сколько интервалов имеют право его превысить

# Старые названия электродов -> схема standard_1020 (нужно для монтажа и топокарт)
OLD_TO_NEW_CHANNELS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

# Стимулы, на которые в BDF не записался триггер: индексы в ПОЛНОМ массиве
# стимулов JSON (Reference+Test, до фильтрации), задаются вручную по записи.
NO_TRIGGER_STIM_INDICES = {
    "2026_08_03": range(2337, 2345),
}

BASE_DATA_DIR = Path(f'data/center_{TARGET_CENTER}')

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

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

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}

CONTRASTS = [3, 6, 9, 12, 15]


def orientation_sign(data_uV, times_ms):
    """Знак TRCA-компоненты по среднему в окне ORIENT_START..ORIENT_END."""
    orient_mask = (times_ms >= ORIENT_START) & (times_ms <= ORIENT_END)
    return -1.0 if np.mean(data_uV[orient_mask]) < 0 else 1.0


def compute_p300_amplitude(data_uV, times_ms, sign=None):
    """
    Извлекает пиковую амплитуду P300 (в мкВ) в окне AMP_START..AMP_END.
    sign задаётся снаружи (один раз на компоненту), чтобы знак не переопределялся
    шумом на каждом усреднении/трайле.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    if sign is None:
        sign = orientation_sign(data_uV, times_ms)
    oriented_signal = data_uV * sign

    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    return float(np.max(oriented_signal[search_mask]))


def compute_p300_latency(data_uV, times_ms, sign=None):
    """
    Извлекает латентность пика P300 (в мс) в окне AMP_START..AMP_END.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    if sign is None:
        sign = orientation_sign(data_uV, times_ms)
    oriented_signal = data_uV * sign

    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    search_times = times_ms[search_mask]
    return float(search_times[np.argmax(oriented_signal[search_mask])])


def jackknife_se(trial_data_uV, times_ms, measure_func, sign):
    """
    Стандартная ошибка нелинейной меры (пик/латентность), измеренной НА СРЕДНЕМ.

    Метод складных ножей (Miller, Patterson & Ulrich, 1998): строим n leave-one-out
    средних, измеряем меру на каждом, SE = sqrt((n-1)/n * sum((theta_i - mean)^2)).
    Это корректная оценка разброса именно той величины, которая нарисована точкой,
    в отличие от SEM по одиночным трайлам.
    """
    n = len(trial_data_uV)
    if n < 2:
        return np.nan

    total = np.sum(trial_data_uV, axis=0)
    values = np.array([
        measure_func((total - trial_data_uV[i]) / (n - 1), times_ms, sign)
        for i in range(n)
    ])
    return float(np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2)))


###################
# Загрузка данных #
###################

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
        eeg_ms = events_base[:, 0] / float(sfreq) * 1000.0
        _check_align(np.diff(eeg_ms) - np.diff(np.asarray(stim_timestamps, dtype=float)))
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
        _check_align(np.diff(eeg_ms[best_offset:best_offset + n_json]) - d_json)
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
    _check_align(d_eeg - np.diff(ts[best_offset:best_offset + n_eeg]))
    return events_base, slice(best_offset, best_offset + n_eeg)


def _check_align(residual_ms):
    """
    Проверяет найденное выравнивание по доле разошедшихся интервалов.

    При верном выравнивании невязка мала ВЕЗДЕ (единичные выбросы допустимы).
    Если триггеры пропали в середине записи, часть последовательности уезжает
    на сотни мс — именно это и ловится, в отличие от проверки по медиане.
    """
    bad_fraction = float(np.mean(np.abs(residual_ms) > ALIGN_MAX_ISI_ERR_MS))
    if bad_fraction > ALIGN_MAX_BAD_FRACTION:
        raise ValueError(
            f"Не удалось выровнять триггеры: {bad_fraction:.1%} интервалов "
            f"расходятся больше чем на {ALIGN_MAX_ISI_ERR_MS:.0f} мс. Вероятно, "
            "триггеры пропали в середине записи — обрезкой по краям не чинится, "
            "нужно занести пропущенные стимулы в NO_TRIGGER_STIM_INDICES."
        )


def person_process(folder_name):
    """Обработка данных от 1 человека"""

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

    filtered_timestamps_json, keep_mask = filter_bad_json_events(timestamps_json)

    all_stim_json = [
        e for e in timestamps_json if e.get("type") in ("Reference", "Test")
    ]

    # Стимулы, на которые не записался триггер, вырезаются с ОБЕИХ сторон:
    # keep_mask задан относительно полного массива стимулов, а
    # filtered_timestamps_json — относительно сохранённых, поэтому и флаги
    # для него берутся как no_trigger[keep_mask].
    no_trigger = np.zeros(len(all_stim_json), dtype=bool)
    no_trigger[list(NO_TRIGGER_STIM_INDICES.get(folder_name, []))] = True
    if no_trigger.any():
        print(
            f"[align] вырезано {int(no_trigger.sum())} стимулов без триггера, "
            f"из них проходили фильтр: {int((no_trigger & keep_mask).sum())}"
        )
        filtered_timestamps_json = [
            rec
            for rec, drop in zip(filtered_timestamps_json, no_trigger[keep_mask])
            if not drop
        ]
        keep_mask = keep_mask[~no_trigger]
        all_stim_json = [e for e, drop in zip(all_stim_json, no_trigger) if not drop]

    all_stim_timestamps = [e["timestamp"] for e in all_stim_json]

    all_events = mne.events_from_annotations(raw)
    events_base = all_events[0][all_events[0][:, 2] == 1]

    # Выравнивание триггеров с ПОЛНЫМ списком стимулов JSON (до keep_mask)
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

    n_unmatched = sum(d is None for d in matched_dir)
    if n_unmatched:
        print(f"ВНИМАНИЕ: {n_unmatched} / {len(matched_dir)} событий не сматчились "
              f"с JSON в пределах {max_diff_ms} мс")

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


########
# TRCA #
########

train_epochs = all_epochs.copy().crop(
    tmin=TRCA_TRAIN_START / 1000.0, 
    tmax=TRCA_TRAIN_END / 1000.0
)

W, eigenvals, S, Q_reg = trca_fit(epochs_data=train_epochs.get_data())

N_COMPONENTS = 4
W_top = W[:, :N_COMPONENTS]

# --- НОВОЕ: вычисление паттернов (топографий) TRCA-компонент ---
train_data = train_epochs.get_data()               # (n_trials, n_channels, n_times)
concat_data = np.concatenate(train_data, axis=1)    # (n_channels, n_trials*n_times)
cov_X = np.cov(concat_data)                         # (n_channels, n_channels)
patterns = cov_X @ W_top                            # (n_channels, N_COMPONENTS)
# -----------------------------------------------------------------

full_data = all_epochs.get_data()
vchans = trca_project_trials(full_data, W_top)
times = all_epochs.times * 1000


########
# PLOT #
########

if SAVE_FIG:
    save_dir = Path("test_results") / f"center_{TARGET_CENTER}_{subject_folder}"
    save_dir.mkdir(parents=True, exist_ok=True)

# --- НОВОЕ: построение топомап паттернов TRCA-компонент ---
fig_topo, axes_topo = plt.subplots(1, N_COMPONENTS, figsize=(4 * N_COMPONENTS, 4))

for i in range(N_COMPONENTS):
    mne.viz.plot_topomap(
        patterns[:, i],
        all_epochs.info,
        axes=axes_topo[i],
        show=False
    )
    axes_topo[i].set_title(f"TRCA Comp {i + 1}")

fig_topo.suptitle(f"TRCA Component Patterns — Subject: {subject_folder}", fontweight="bold")
plt.tight_layout()

if SAVE_FIG:
    save_path_topo = save_dir / "trca_component_patterns_topomap.png"
    plt.savefig(save_path_topo, dpi=300, bbox_inches="tight")
    print(f"Сохранена топокарта паттернов: {save_path_topo}")

plt.show()
# -----------------------------------------------------------

for comp_idx in range(N_COMPONENTS):
    if (comp_idx + 1) not in COMPONENTS_TO_PLOT:
        continue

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

    # Знак компоненты определяется ОДИН раз по среднему всех трайлов
    component_sign = orientation_sign(epochs_vc.average().data[0] * 1e6, times)

    # 1. Построение ERP по контрастам
    fig, ax = plt.subplots(figsize=(10, 6))
    amps_dict = {}
    amps_sem_dict = {}
    lat_dict = {}
    lat_sem_dict = {}

    for c in CONTRASTS:
        sub_epochs = epochs_vc[f'dE == {c}']
        n_trials = len(sub_epochs)

        if n_trials > 0:
            evoked = sub_epochs.average()
            data_uV = evoked.data[0] * 1e6
            amps_dict[c] = compute_p300_amplitude(data_uV, times, component_sign)
            lat_dict[c] = compute_p300_latency(data_uV, times, component_sign)

            # Усы: SE меры, измеренной на СРЕДНЕМ (метод складных ножей),
            # а не SEM по одиночным трайлам
            trial_data_uV = sub_epochs.get_data()[:, 0, :] * 1e6
            amps_sem_dict[c] = jackknife_se(
                trial_data_uV, times, compute_p300_amplitude, component_sign
            )
            lat_sem_dict[c] = jackknife_se(
                trial_data_uV, times, compute_p300_latency, component_sign
            )

            ax.plot(
                times, 
                data_uV, 
                linewidth=2.0, 
                label=f"dE = {c} (N = {n_trials})"
            )
        else:
            amps_dict[c] = np.nan
            amps_sem_dict[c] = np.nan
            lat_dict[c] = np.nan
            lat_sem_dict[c] = np.nan

    ax.axvspan(TRCA_TRAIN_START, TRCA_TRAIN_END, color="red", alpha=0.1, label="TRCA Train Window")
    ax.axvspan(AMP_START, AMP_END, color="blue", alpha=0.1, label="Amplitude/Latency Search Window")
    ax.axhline(0, color="black", linestyle="--", alpha=0.4)
    ax.axvline(0, color="black", linestyle="--", alpha=0.4)

    ax.set_title(
        f"TRCA Component {comp_idx + 1} ERP by Contrast — Subject: {subject_folder}", 
        fontsize=13, 
        fontweight="bold"
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Contrast & Trial Count", loc="upper right", fontsize=9)

    plt.tight_layout()

    if SAVE_FIG:
        file_name = f"trca_comp_{comp_idx + 1}_avg_by_contrast.png"
        save_path = save_dir / file_name
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Сохранен график ERP: {save_path}")

    plt.show()

    # 2. Построение графика зависимости амплитуды от контраста
    fig_amp, ax_amp = plt.subplots(figsize=(7, 5))
    
    valid_contrasts = [c for c in CONTRASTS if not np.isnan(amps_dict[c])]
    valid_amps = [amps_dict[c] for c in valid_contrasts]
    valid_amps_sem = [amps_sem_dict[c] for c in valid_contrasts]

    ax_amp.errorbar(
        valid_contrasts, 
        valid_amps, 
        yerr=valid_amps_sem,
        marker="o", 
        linewidth=2.0, 
        color="purple",
        capsize=4,
        label="P300 Peak (±SE, jackknife)"
    )

    ax_amp.set_title(
        f"P300 Amplitude vs Contrast — Comp {comp_idx + 1} ({subject_folder})", 
        fontsize=12, 
        fontweight="bold"
    )
    ax_amp.set_xlabel("Contrast (dE)")
    ax_amp.set_ylabel("P300 Peak Amplitude (µV)")
    ax_amp.set_xticks(CONTRASTS)
    ax_amp.grid(True, linestyle=":", alpha=0.6)
    ax_amp.legend(loc="upper left")

    plt.tight_layout()

    if SAVE_FIG:
        file_name_amp = f"trca_comp_{comp_idx + 1}_p300_amplitude_vs_contrast.png"
        save_path_amp = save_dir / file_name_amp
        plt.savefig(save_path_amp, dpi=300, bbox_inches="tight")
        print(f"Сохранен график амплитуды: {save_path_amp}")

    plt.show()

    # 3. Построение графика зависимости латентности от контраста
    fig_lat, ax_lat = plt.subplots(figsize=(7, 5))

    valid_lats = [lat_dict[c] for c in valid_contrasts]
    valid_lats_sem = [lat_sem_dict[c] for c in valid_contrasts]

    ax_lat.errorbar(
        valid_contrasts,
        valid_lats,
        yerr=valid_lats_sem,
        marker="o",
        linewidth=2.0,
        color="teal",
        capsize=4,
        label="P300 Latency (±SE, jackknife)"
    )

    ax_lat.set_title(
        f"P300 Latency vs Contrast — Comp {comp_idx + 1} ({subject_folder})",
        fontsize=12,
        fontweight="bold"
    )
    ax_lat.set_xlabel("Contrast (dE)")
    ax_lat.set_ylabel("P300 Peak Latency (ms)")
    ax_lat.set_xticks(CONTRASTS)
    ax_lat.grid(True, linestyle=":", alpha=0.6)
    ax_lat.legend(loc="upper left")

    plt.tight_layout()

    if SAVE_FIG:
        file_name_lat = f"trca_comp_{comp_idx + 1}_p300_latency_vs_contrast.png"
        save_path_lat = save_dir / file_name_lat
        plt.savefig(save_path_lat, dpi=300, bbox_inches="tight")
        print(f"Сохранен график латентности: {save_path_lat}")

    plt.show()