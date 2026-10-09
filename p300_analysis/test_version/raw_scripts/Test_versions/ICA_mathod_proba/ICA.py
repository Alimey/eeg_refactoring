import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
from mne_icalabel import label_components
import matplotlib.pyplot as plt

from p300_analysis.test_version.raw_scripts.Test_versions.ICA_mathod_proba.trca import trca_fit, trca_project_trials


#####################
# Парамерты скрипта #
#####################

TARGET_CENTER = 0
TARGET_PERSON = 1
CHANNEL_SET_ID = 5 # от 1 до 6

P150_START = 100
P150_END = 200

P300_START = 250
P300_END = 550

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

SELECTED_CHANNELS = CHANNEL_SETS[CHANNEL_SET_ID]

###################
# Загрузка данных #
###################

def person_process(folder_name):
    """Обработка данных от 1 человека с помощью ICA"""

    input_folder = BASE_DATA_DIR / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")

    raw.filter(2.0, 30.0)

    # ICA
    raw.info["bads"] = BAD_CHANNELS[folder_name] # был плох на топомапе
    raw.interpolate_bads()

    raw.set_eeg_reference(ref_channels="average", projection=False)

    ica = mne.preprocessing.ICA(
        n_components=0.99, method="fastica", random_state=42
    )

    ica.fit(raw)

    ica_labels = label_components(raw, ica, method='iclabel')
    ica.exclude = [idx for idx, label in enumerate(ica_labels["labels"]) if label in ["eye", "heart", "muscle"]]

    ica.apply(raw)

    with open(timestamps_path, "r", encoding="utf-8") as f:
        timestamps_json = json.load(f)
    timestamps = pd.DataFrame(timestamps_json)

    all_events = mne.events_from_annotations(raw)
    events = all_events[0][all_events[0][:, 2] == 1]

    print(f'events: {len(events)}, timestamps: {len(timestamps)}')

    eeg_events_time = raw.times[events[:, 0]] * 1000

    matched_dir = []
    matched_dE = []
    max_diff_ms = 50.0

    for t_eeg in eeg_events_time:
        diffs = np.abs(timestamps["timestamp"].values - t_eeg)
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

    ch_to_pick = [ch for ch in SELECTED_CHANNELS if ch in raw.ch_names]
    raw.pick(ch_to_pick)

    print(
        f"Отобраны каналы ({len(ch_to_pick)} штук): {ch_to_pick} \n В raw файле отсутствовали из нужных: {list(set(SELECTED_CHANNELS) - set(ch_to_pick))}"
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

    reject_criteria = dict(eeg=120e-6)

    all_epochs.drop_bad(reject=reject_criteria)
    all_epochs.plot_drop_log()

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
        evokeds_combined[(d, c)] = all_epochs[f'direction == "{d}" and dE == {c}'].copy().crop(tmin=P150_START / 1000.0, tmax=P150_END / 1000.0)

for c in CONTRASTS:
    for d in DIRECTIONS:
        print(f"""(dir_{d}, dE_{c}): {len(all_epochs[f'dE == {c} and direction == "{d}"'])} эпох""")

########
# TRCA #
########

amps = {}
plot_data = {}

for keys, epochs in evokeds_combined.items():
    W, eigenvals, S, Q_reg = trca_fit(epochs_data=epochs.get_data())
    W_best = W[:, :1]

    vchans = trca_project_trials(epochs.get_data(), W_best)[0]
    amps[keys] = np.max(np.abs(vchans), axis=1)
    plot_data[keys] = [amps[keys].mean(), amps[keys].std()]

########
# PLOT #
########

# 1. Формирование DataFrame из вычисленных данных
records = []
for (direction, contrast), (mean_val, std_val) in plot_data.items():
    records.append({
        "direction": direction,
        "contrast": contrast,
        "mean_amp": mean_val * 1e6,  # переводим В в мкВ (если данные в Вольтах)
        "std_amp": std_val * 1e6
    })

df_plot = pd.DataFrame(records)

# 2. Отрисовка
plt.figure(figsize=(10, 6))

for direction in DIRECTIONS:
    df_dir = df_plot[df_plot["direction"] == direction].sort_values("contrast")
    
    plt.plot(
        df_dir["contrast"], 
        df_dir["mean_amp"], 
        marker='o', 
        linewidth=2, 
        label=f'Direction {direction}'
    )
    
    # Добавление области разброса (mean ± std)
    plt.fill_between(
        df_dir["contrast"], 
        df_dir["mean_amp"] - df_dir["std_amp"], 
        df_dir["mean_amp"] + df_dir["std_amp"], 
        alpha=0.15
    )

plt.title(f"TRCA Peak Amplitude P300 (Subject: {subject_folder})")
plt.xlabel("Contrast (dE)")
plt.ylabel("Peak Amplitude (µV)")
plt.xticks(CONTRASTS)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(title="Direction")
plt.tight_layout()
plt.show()