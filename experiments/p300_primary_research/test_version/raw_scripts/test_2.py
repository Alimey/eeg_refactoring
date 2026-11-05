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

CHANNEL_SET_ID = 5  # от 1 до 6
SAVE_FIG = True

P150_START = 100
P150_END = 200

P300_START = 100
P300_END = 600

N_COMPONENTS = 4
TARGET_COMP_IDX = 0  # Выбираем 1-ю компоненту TRCA (индекс 0) для межсубъектного анализа

DATA_FOLDERS_DICT = {
    0: ['2026_07_31_1', '2026_07_31_2', '2026_08_06_2'],
    1: ['2026_08_08', '2026_08_10', '2026_08_11']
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

SELECTED_CHANNELS = CHANNEL_SETS[CHANNEL_SET_ID]
CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]


###################
# Загрузка данных #
###################

def person_process(center_id, folder_name):
    input_folder = Path(f'data/center_{center_id}') / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")

    avail_channels = [ch for ch in SELECTED_CHANNELS if ch in raw.ch_names]
    if avail_channels:
        raw.pick(avail_channels)
    else:
        raise ValueError(f"Ни один канал из SELECTED_CHANNELS не найден в {eeg_path}")

    raw.filter(0.5, 70.0)
    raw.notch_filter([50, 100, 150])

    with open(timestamps_path, "r", encoding="utf-8") as f:
        timestamps_json = json.load(f)

    filtered_timestamps_json, keep_mask = filter_bad_json_events(timestamps_json)
    timestamps = pd.DataFrame(filtered_timestamps_json)

    all_events = mne.events_from_annotations(raw)
    events_base = all_events[0][all_events[0][:, 2] == 1]
    events = events_base[keep_mask]

    eeg_events_time = raw.times[events[:, 0]] * 1000
    predicted_pc_t = fit_clock(eeg_events_time, timestamps["timestamp"].values)

    matched_dir, matched_dE = [], []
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

    df_meta = pd.DataFrame({
        "direction": matched_dir,
        "dE": matched_dE,
        "eeg_time_ms": eeg_events_time,
    })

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


#####################################
# Сбор и усреднение по всем людям   #
#####################################

# Структура хранения усреднённых ERP для каждого человека:
# erps_by_center[center_id][subject_folder][(direction, contrast)] = (erpg_array_uV, trial_count)
erps_by_center = {0: {}, 1: {}}
times = None

for center_id, subject_list in DATA_FOLDERS_DICT.items():
    for subject_folder in subject_list:
        print(f"\n--- Обработка: Center {center_id}, Subject {subject_folder} ---")
        try:
            epochs = person_process(center_id, subject_folder)
        except Exception as e:
            print(f"Ошибка при загрузке {subject_folder}: {e}")
            continue

        if times is None:
            times = epochs.times * 1000

        # TRCA
        train_epochs = epochs.copy().crop(tmin=P300_START / 1000.0, tmax=P300_END / 1000.0)
        W, eigenvals, S, Q_reg = trca_fit(epochs_data=train_epochs.get_data())
        W_top = W[:, :N_COMPONENTS]

        full_data = epochs.get_data()
        vchans = trca_project_trials(full_data, W_top)

        # Берём выбранную компоненту (TRCA_Comp_1)
        comp_data = vchans[TARGET_COMP_IDX]

        info_vc = mne.create_info(
            ch_names=[f"TRCA_Comp_{TARGET_COMP_IDX + 1}"],
            sfreq=epochs.info["sfreq"],
            ch_types=["eeg"]
        )
        epochs_vc = mne.EpochsArray(
            data=comp_data[:, np.newaxis, :],
            info=info_vc,
            tmin=epochs.tmin,
            metadata=epochs.metadata,
            verbose=False
        )

        subject_erps = {}
        for d in DIRECTIONS:
            for c in CONTRASTS:
                sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
                n_trials = len(sub_epochs)
                if n_trials > 0:
                    evoked_data = sub_epochs.average().data[0] * 1e6
                else:
                    evoked_data = np.zeros(len(times))
                subject_erps[(d, c)] = (evoked_data, n_trials)

        erps_by_center[center_id][subject_folder] = subject_erps

save_dir = Path("group_results")
if SAVE_FIG:
    save_dir.mkdir(parents=True, exist_ok=True)

# Иратервал для расчёта P300 amplitude (пик в окне)
p300_mask = (times >= P300_START) & (times <= P300_END)


def get_p300_amp(erp_signal):
    return np.max(erp_signal[p300_mask])


########################################################
# 1. Графики по (Центр, Направление, Контраст)         #
########################################################

# Агрегация по центрам: center_dir_contrast_erp[center][(direction, contrast)] = (mean_erp, total_trials)
center_dir_contrast_erp = {0: {}, 1: {}}

for center_id in [0, 1]:
    subjects_data = erps_by_center[center_id]
    if not subjects_data:
        continue

    for d in DIRECTIONS:
        for c in CONTRASTS:
            signals = [subj[(d, c)][0] for subj in subjects_data.values() if (d, c) in subj]
            trials = [subj[(d, c)][1] for subj in subjects_data.values() if (d, c) in subj]

            mean_signal = np.mean(signals, axis=0) if signals else np.zeros_like(times)
            total_n = sum(trials)
            center_dir_contrast_erp[center_id][(d, c)] = (mean_signal, total_n)

    # Визуализация для Центра
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    fig_p300, ax_p300 = plt.subplots(figsize=(8, 6))

    for d_idx, d in enumerate(DIRECTIONS):
        ax = axes[d_idx]
        p300_amps = []

        for c in CONTRASTS:
            sig, n_trials = center_dir_contrast_erp[center_id][(d, c)]
            ax.plot(times, sig, linewidth=1.8, label=f"dE = {c} (N = {n_trials})")
            p300_amps.append(get_p300_amp(sig))

        ax.axvspan(P300_START, P300_END, color="red", alpha=0.1)
        ax.axhline(0, color="black", linestyle="--", alpha=0.4)
        ax.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax.set_title(f"Direction: {d}")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(title="Contrast & Total Trials", loc="upper right", fontsize=8)

        # График зависимости P300 от контраста
        ax_p300.plot(CONTRASTS, p300_amps, marker='o', linewidth=2, label=f"Dir: {d}")

    fig.suptitle(f"ERP по направлениям и контрастам — Center {center_id}", fontsize=14, fontweight="bold")
    fig.tight_layout()

    ax_p300.set_title(f"P300 Amplitude vs Contrast — Center {center_id}", fontsize=12, fontweight="bold")
    ax_p300.set_xlabel("Contrast (dE)")
    ax_p300.set_ylabel("Peak P300 Amplitude (µV)")
    ax_p300.grid(True, linestyle=":", alpha=0.6)
    ax_p300.legend()
    fig_p300.tight_layout()

    if SAVE_FIG:
        fig.savefig(save_dir / f"center_{center_id}_erp_by_direction.png", dpi=300)
        fig_p300.savefig(save_dir / f"center_{center_id}_p300_vs_contrast.png", dpi=300)

    plt.show()


########################################################
# 2. Графики по (Центр, Контраст) — усредняя направления #
########################################################

fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
fig_p300, ax_p300 = plt.subplots(figsize=(8, 6))

center_contrast_erp = {0: {}, 1: {}}

for center_id in [0, 1]:
    ax = axes[center_id]
    p300_amps = []

    for c in CONTRASTS:
        sigs = [center_dir_contrast_erp[center_id][(d, c)][0] for d in DIRECTIONS]
        trials = [center_dir_contrast_erp[center_id][(d, c)][1] for d in DIRECTIONS]

        mean_sig = np.mean(sigs, axis=0)
        total_n = sum(trials)
        center_contrast_erp[center_id][c] = (mean_sig, total_n)

        ax.plot(times, mean_sig, linewidth=2, label=f"dE = {c} (N = {total_n})")
        p300_amps.append(get_p300_amp(mean_sig))

    ax.axvspan(P300_START, P300_END, color="red", alpha=0.1, label="P300 Window")
    ax.axhline(0, color="black", linestyle="--", alpha=0.4)
    ax.axvline(0, color="black", linestyle="--", alpha=0.4)
    ax.set_title(f"Center {center_id}")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Contrast & Total Trials")

    ax_p300.plot(CONTRASTS, p300_amps, marker='s', linewidth=2, label=f"Center {center_id}")

fig.suptitle("ERP по контрастам (усреднено по направлениям)", fontsize=14, fontweight="bold")
fig.tight_layout()

ax_p300.set_title("P300 Amplitude vs Contrast по центрам", fontsize=12, fontweight="bold")
ax_p300.set_xlabel("Contrast (dE)")
ax_p300.set_ylabel("Peak P300 Amplitude (µV)")
ax_p300.grid(True, linestyle=":", alpha=0.6)
ax_p300.legend()
fig_p300.tight_layout()

if SAVE_FIG:
    fig.savefig(save_dir / "centers_erp_by_contrast.png", dpi=300)
    fig_p300.savefig(save_dir / "centers_p300_vs_contrast.png", dpi=300)

plt.show()


########################################################
# 3. Графики по Контрастам (усредняя Центры)           #
########################################################

fig, ax = plt.subplots(figsize=(10, 6))
fig_p300, ax_p300 = plt.subplots(figsize=(8, 6))

global_p300_amps = []

for c in CONTRASTS:
    sigs = [center_contrast_erp[center_id][c][0] for center_id in [0, 1]]
    trials = [center_contrast_erp[center_id][c][1] for center_id in [0, 1]]

    mean_sig = np.mean(sigs, axis=0)
    total_n = sum(trials)

    ax.plot(times, mean_sig, linewidth=2, label=f"dE = {c} (N = {total_n})")
    global_p300_amps.append(get_p300_amp(mean_sig))

ax.axvspan(P300_START, P300_END, color="red", alpha=0.1, label="P300 Window")
ax.axhline(0, color="black", linestyle="--", alpha=0.4)
ax.axvline(0, color="black", linestyle="--", alpha=0.4)
ax.set_title("Общий ERP по контрастам (усреднено по центрам и направлениям)", fontsize=14, fontweight="bold")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Amplitude (µV)")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(title="Contrast & Total Trials")
fig.tight_layout()

ax_p300.plot(CONTRASTS, global_p300_amps, marker='d', color='purple', linewidth=2.5, label="Общий P300")
ax_p300.set_title("Общая зависимость P300 Amplitude от контраста", fontsize=12, fontweight="bold")
ax_p300.set_xlabel("Contrast (dE)")
ax_p300.set_ylabel("Peak P300 Amplitude (µV)")
ax_p300.grid(True, linestyle=":", alpha=0.6)
ax_p300.legend()
fig_p300.tight_layout()

if SAVE_FIG:
    fig.savefig(save_dir / "global_erp_by_contrast.png", dpi=300)
    fig_p300.savefig(save_dir / "global_p300_vs_contrast.png", dpi=300)

plt.show()
