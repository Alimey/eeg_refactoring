"""
Строит 4 полотна по 4 графика в каждом. Каждое полотно — компонента TRCA, графики — усредненные по людям ERP в соответствие 
с направлениями, разноцветные линии — контрасты.

Строит 4 полотна по 4 графика в каждом для соответствующих зависимостей амплитуд от контраста.

Строит 1 полотно с 2 графиками: усредненных по направлениям ERP. 2 графика == 2 центра.

Строит к прошлому графику зависимость амплитуды от контраста.

Строит 1 график усредненного по всему, что есть, ERP.

Строит к нему зависимость амплитуды от контраста.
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
# Парамерты скрипта #
#####################

SAVE_FIG = False

AMP_START = 250
AMP_END = 600

TRCA_TRAIN_START = 100
TRCA_TRAIN_END = 600

CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]

N_COMPONENTS = 1          # сколько TRCA-компонентов обучать
COMPONENT_IDX = 0         # 0 = первый (сильнейший) TRCA-компонент — используется для группового анализа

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

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}


###################
# Загрузка данных #
###################

def person_process(folder_name, center):
    """Обработка данных от 1 человека с помощью ICA"""

    input_folder = Path(f'data/center_{center}') / folder_name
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
    timestamps = pd.DataFrame(filtered_timestamps_json)

    all_events = mne.events_from_annotations(raw)
    events_base = all_events[0][all_events[0][:, 2] == 1]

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


##########################################################################
# ГРУППОВОЙ АНАЛИЗ: все люди, оба центра                                 #
#                                                                         #
# Допущение: для группового анализа используется только ПЕРВЫЙ           #
# TRCA-компонент каждого человека (самый сильный по собственному         #
# значению), т.к. TRCA-компоненты индивидуальны для каждого испытуемого  #
# и сравнивать/усреднять их напрямую можно только для одноимённого       #
# (по номеру/силе) компонента. Если нужно повторить анализ для другого   #
# компонента — поменяйте COMPONENT_IDX выше.                             #
##########################################################################


def compute_person_erp(center, person_idx, component_idx=COMPONENT_IDX, n_components=N_COMPONENTS):
    """
    Обрабатывает эпохи одного человека: обучает TRCA на его собственных
    данных в окне P300, проецирует ВСЕ эпохи (-0.2..0.8 c) на TRCA-компоненты
    и усредняет выбранный виртуальный канал внутри групп (направление, контраст).

    Возвращает:
        person_erp: dict {(direction, contrast): {'data': np.array в мкВ, 'n_trials': int} | None}
        times_ms:   np.array с временной осью в мс
    """
    folder_name = DATA_FOLDERS_DICT[center][person_idx]
    print(f"\n=== Групповой анализ: центр {center}, человек {person_idx} ({folder_name}) ===")

    epochs = person_process(folder_name, center)

    # Обучение TRCA на окне P300
    train_epochs = epochs.copy().crop(tmin=TRCA_TRAIN_START / 1000.0, tmax=TRCA_TRAIN_END / 1000.0)
    W, eigenvals, S, Q_reg = trca_fit(epochs_data=train_epochs.get_data())
    W_top = W[:, :n_components]

    # Проекция всех исходных эпох на TRCA-компоненты
    full_data = epochs.get_data()
    vchans = trca_project_trials(full_data, W_top)

    comp_data = vchans[component_idx]  # shape: (n_trials, n_times)

    info_vc = mne.create_info(
        ch_names=[f"TRCA_Comp_{component_idx + 1}"],
        sfreq=epochs.info["sfreq"],
        ch_types=["eeg"],
    )
    epochs_vc = mne.EpochsArray(
        data=comp_data[:, np.newaxis, :],
        info=info_vc,
        tmin=epochs.tmin,
        metadata=epochs.metadata,
        verbose=False,
    )

    person_erp = {}
    for d in DIRECTIONS:
        for c in CONTRASTS:
            sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
            n_trials = len(sub_epochs)
            if n_trials > 0:
                evoked = sub_epochs.average()
                person_erp[(d, c)] = {
                    "data": evoked.data[0] * 1e6,  # мкВ
                    "n_trials": n_trials,
                }
            else:
                person_erp[(d, c)] = None

    return person_erp, epochs_vc.times * 1000.0  # мс


# 1. Обрабатываем всех людей во всех центрах
CENTERS = sorted(DATA_FOLDERS_DICT.keys())

per_person_results = {}  # per_person_results[center][person_idx] = person_erp
group_times_ms = None

for center in CENTERS:
    per_person_results[center] = {}
    for person_idx in range(len(DATA_FOLDERS_DICT[center])):
        try:
            person_erp, times_ms = compute_person_erp(center, person_idx)
        except Exception as e:
            print(f"!!! Пропуск: центр {center}, человек {person_idx} — ошибка: {e}")
            continue

        if group_times_ms is None:
            group_times_ms = times_ms
        elif len(times_ms) != len(group_times_ms):
            print(
                f"!!! Внимание: у центра {center}, человека {person_idx} другая "
                f"длина временной оси ({len(times_ms)} vs {len(group_times_ms)}). Человек пропущен."
            )
            continue

        per_person_results[center][person_idx] = person_erp

group_times = group_times_ms


def average_group(entries):
    """entries: список dict {'data':..., 'n_trials':...} (без None).
    Возвращает (усреднённые данные в мкВ, суммарное число эпох) либо (None, 0)."""
    entries = [e for e in entries if e is not None]
    if not entries:
        return None, 0
    stacked = np.stack([e["data"] for e in entries], axis=0)
    mean_data = stacked.mean(axis=0)
    total_n = sum(e["n_trials"] for e in entries)
    return mean_data, total_n


# 2. Усредняем по людям -> сигналы для троек (центр, направление, контраст)
erp_by_center_dir_contrast = {}

for center in CENTERS:
    persons = per_person_results[center]
    for d in DIRECTIONS:
        for c in CONTRASTS:
            entries = [persons[p][(d, c)] for p in persons]
            mean_data, total_n = average_group(entries)
            erp_by_center_dir_contrast[(center, d, c)] = {"data": mean_data, "n_total": total_n}

# 3. Усредняем по направлениям -> сигналы для двоек (центр, контраст)
erp_by_center_contrast = {}

for center in CENTERS:
    for c in CONTRASTS:
        entries = [erp_by_center_dir_contrast[(center, d, c)] for d in DIRECTIONS]
        entries = [e for e in entries if e["data"] is not None]
        if entries:
            stacked = np.stack([e["data"] for e in entries], axis=0)
            mean_data = stacked.mean(axis=0)
            total_n = sum(e["n_total"] for e in entries)
        else:
            mean_data, total_n = None, 0
        erp_by_center_contrast[(center, c)] = {"data": mean_data, "n_total": total_n}

# 4. Усредняем по центрам -> сигналы по контрастам
erp_by_contrast = {}

for c in CONTRASTS:
    entries = [erp_by_center_contrast[(center, c)] for center in CENTERS]
    entries = [e for e in entries if e["data"] is not None]
    if entries:
        stacked = np.stack([e["data"] for e in entries], axis=0)
        mean_data = stacked.mean(axis=0)
        total_n = sum(e["n_total"] for e in entries)
    else:
        mean_data, total_n = None, 0
    erp_by_contrast[c] = {"data": mean_data, "n_total": total_n}


def p300_amplitude(data_uV, times_ms, start=AMP_START, end=AMP_END):
    """Средняя амплитуда сигнала (в мкВ) в окне [start, end] мс."""
    if data_uV is None:
        return np.nan
    mask = (times_ms >= start) & (times_ms <= end)
    return float(np.mean(data_uV[mask]))


CONTRAST_COLORS = plt.cm.viridis(np.linspace(0, 1, len(CONTRASTS)))
CONTRAST_COLOR_MAP = {c: CONTRAST_COLORS[i] for i, c in enumerate(CONTRASTS)}

if SAVE_FIG:
    group_save_dir = Path("test_results") / "group_analysis"
    group_save_dir.mkdir(parents=True, exist_ok=True)


def save_and_show(fig, filename):
    if SAVE_FIG:
        path = group_save_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Сохранен график: {path}")
    plt.show()


#####################################################
# УРОВЕНЬ 1: (центр, направление, контраст)          #
#####################################################

for center in CENTERS:
    # --- ERP: холст 2x2 (направления), линии = контрасты ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    for d_idx, d in enumerate(DIRECTIONS):
        ax = axes[d_idx]
        for c in CONTRASTS:
            item = erp_by_center_dir_contrast[(center, d, c)]
            if item["data"] is None:
                continue
            ax.plot(
                group_times,
                item["data"],
                linewidth=1.8,
                color=CONTRAST_COLOR_MAP[c],
                label=f"dE = {c} (N = {item['n_total']})",
            )
        ax.axvspan(TRCA_TRAIN_START, TRCA_TRAIN_END, color="red", alpha=0.1, label="P300 Window")
        ax.axhline(0, color="black", linestyle="--", alpha=0.4)
        ax.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax.set_title(f"Direction: {d}")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(title="Contrast & Total Trials", loc="upper right", fontsize=8)

    fig.suptitle(f"Grand-average ERP (TRCA comp. {COMPONENT_IDX + 1}) — Center {center}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_and_show(fig, f"center_{center}_erp_by_direction_contrast.png")

    # --- Амплитуда P300 vs контраст: 1 холст, линии = направления ---
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for d in DIRECTIONS:
        amps = [p300_amplitude(erp_by_center_dir_contrast[(center, d, c)]["data"], group_times) for c in CONTRASTS]
        ax2.plot(CONTRASTS, amps, marker="o", linewidth=1.8, label=f"Direction {d}")
    ax2.set_title(f"P300 amplitude vs contrast — Center {center}")
    ax2.set_xlabel("Contrast (dE)")
    ax2.set_ylabel(f"Mean amplitude {TRCA_TRAIN_START}-{TRCA_TRAIN_END} ms (µV)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    save_and_show(fig2, f"center_{center}_p300_amplitude_vs_contrast_by_direction.png")


#####################################################
# УРОВЕНЬ 2: (центр, контраст)                       #
#####################################################

fig, axes = plt.subplots(1, len(CENTERS), figsize=(7 * len(CENTERS), 5), sharey=True)
if len(CENTERS) == 1:
    axes = [axes]

for ax, center in zip(axes, CENTERS):
    for c in CONTRASTS:
        item = erp_by_center_contrast[(center, c)]
        if item["data"] is None:
            continue
        ax.plot(
            group_times,
            item["data"],
            linewidth=1.8,
            color=CONTRAST_COLOR_MAP[c],
            label=f"dE = {c} (N = {item['n_total']})",
        )
    ax.axvspan(TRCA_TRAIN_START, TRCA_TRAIN_END, color="red", alpha=0.1, label="P300 Window")
    ax.axhline(0, color="black", linestyle="--", alpha=0.4)
    ax.axvline(0, color="black", linestyle="--", alpha=0.4)
    ax.set_title(f"Center {center} (averaged over directions)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Contrast & Total Trials", loc="upper right", fontsize=8)

fig.suptitle("Grand-average ERP by center (averaged over directions)", fontsize=14, fontweight="bold")
plt.tight_layout()
save_and_show(fig, "erp_by_center_contrast.png")

# --- Амплитуда P300 vs контраст: 1 холст, линии = центры ---
fig2, ax2 = plt.subplots(figsize=(7, 5))
for center in CENTERS:
    amps = [p300_amplitude(erp_by_center_contrast[(center, c)]["data"], group_times) for c in CONTRASTS]
    ax2.plot(CONTRASTS, amps, marker="o", linewidth=1.8, label=f"Center {center}")
ax2.set_title("P300 amplitude vs contrast, by center")
ax2.set_xlabel("Contrast (dE)")
ax2.set_ylabel(f"Mean amplitude {TRCA_TRAIN_START}-{TRCA_TRAIN_END} ms (µV)")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(fontsize=8)
plt.tight_layout()
save_and_show(fig2, "p300_amplitude_vs_contrast_by_center.png")


#####################################################
# УРОВЕНЬ 3: контраст (усреднено по центрам)          #
#####################################################

fig, ax = plt.subplots(figsize=(9, 6))
for c in CONTRASTS:
    item = erp_by_contrast[c]
    if item["data"] is None:
        continue
    ax.plot(
        group_times,
        item["data"],
        linewidth=1.8,
        color=CONTRAST_COLOR_MAP[c],
        label=f"dE = {c} (N = {item['n_total']})",
    )
ax.axvspan(TRCA_TRAIN_START, TRCA_TRAIN_END, color="red", alpha=0.1, label="P300 Window")
ax.axhline(0, color="black", linestyle="--", alpha=0.4)
ax.axvline(0, color="black", linestyle="--", alpha=0.4)
ax.set_title("Grand-average ERP by contrast (averaged over centers & directions)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Amplitude (µV)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(title="Contrast & Total Trials", loc="upper right", fontsize=8)
plt.tight_layout()
save_and_show(fig, "erp_by_contrast.png")

# --- Амплитуда P300 vs контраст: итоговый холст, одна линия ---
fig2, ax2 = plt.subplots(figsize=(7, 5))
amps = [p300_amplitude(erp_by_contrast[c]["data"], group_times) for c in CONTRASTS]
ax2.plot(CONTRASTS, amps, marker="o", linewidth=1.8, color="black")
ax2.set_title("P300 amplitude vs contrast (grand average)")
ax2.set_xlabel("Contrast (dE)")
ax2.set_ylabel(f"Mean amplitude {TRCA_TRAIN_START}-{TRCA_TRAIN_END} ms (µV)")
ax2.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
save_and_show(fig2, "p300_amplitude_vs_contrast_grand_average.png")