import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import mne

from utils.trca import *

##########################################
# Настройки: выбор центра и каналов      #
##########################################

TARGET_CENTER = 0
CHANNEL_SET_ID = 1 # от 1 до 6

BASE_DATA_DIR = Path(f'data/center_{TARGET_CENTER}')
BASE_OUTPUT_DIR = Path('trca_trained_model_data/main')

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

SELECTED_CHANNELS = CHANNEL_SETS[CHANNEL_SET_ID]

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}

##########################################
# Цикл по людям (папкам) для центра     #
##########################################

subject_folders = DATA_FOLDERS_DICT[TARGET_CENTER]

for folder_name in subject_folders:
    input_folder = BASE_DATA_DIR / folder_name
    output_dir = BASE_OUTPUT_DIR / f'center_{TARGET_CENTER}' / f'channel_set_{CHANNEL_SET_ID}' / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    eeg_path = input_folder / FILE_NAMES['EEG']
    timestamps_path = input_folder / FILE_NAMES['timestamps']

    if not eeg_path.exists() or not timestamps_path.exists():
        continue

    # Загрузка и фильтрация ЭЭГ
    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    
    # Отбор только тех каналов из списка, которые присутствуют в конкретном файле
    ch_to_pick = [ch for ch in SELECTED_CHANNELS if ch in raw.ch_names]
    print(ch_to_pick)
    raw.pick(ch_to_pick)
    
    raw.filter(2.0, 40.0)
    raw.notch_filter([50.0, 100.0, 150.0, 200.0])

    # Загрузка временных меток
    with open(timestamps_path, 'r', encoding='utf-8') as f:
        timestamps_json = json.load(f)
    timestamps = pd.DataFrame(timestamps_json)

    # Разметка данных
    all_events = mne.events_from_annotations(raw)
    events = all_events[0][all_events[0][:, 2] == 1]

    # Сопоставление меток ДО нарезки на эпохи
    eeg_event_times_sec = raw.times[events[:, 0] - raw.first_samp] * 1000

    matched_dir = []
    matched_dE = []
    max_diff_ms = 50.0

    for t_eeg in eeg_event_times_sec:
        diffs = np.abs(timestamps['timestamp'].values - t_eeg)
        best_idx = np.argmin(diffs)

        if diffs[best_idx] < max_diff_ms:
            matched_dir.append(timestamps.iloc[best_idx]['direction'])
            matched_dE.append(timestamps.iloc[best_idx]['dE'])
        else:
            matched_dir.append(None)
            matched_dE.append(np.nan)

    df_meta = pd.DataFrame({
        'direction': matched_dir,
        'dE': matched_dE,
        'eeg_time_ms': eeg_event_times_sec
    })

    # Передача metadata прямо в Epochs (MNE сам отсинхронизирует метаданные)
    epochs_vis = mne.Epochs(
        raw,
        events=events,
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0),
        metadata=df_meta,
        preload=True
    )
    epochs_trca = epochs_vis.copy().crop(tmin=0.0, tmax=0.6)

    # Берём актуальные отфильтрованные массивы из metadata объекте Epochs
    dir_array = epochs_vis.metadata['direction'].values
    dE_array = epochs_vis.metadata['dE'].values

    # Обучение TRCA по каждому направлению и сохранение моделей
    unique_directions = np.unique([d for d in dir_array if d is not None and pd.notna(d)])

    for direction in unique_directions:
        dir_mask = (dir_array == direction)

        X_train_dir = epochs_trca[dir_mask].get_data()
        X_vis_dir = epochs_vis[dir_mask].get_data()

        W_dir, eigvals_dir, S_dir, Q_dir = trca_fit(X_train_dir)
        W_top = W_dir[:, :1]
        vchans_dir = trca_project_trials(X_vis_dir, W_top)[0]
        dE_array_dir = dE_array[dir_mask]

        file_path = output_dir / f'trca_model_dir_{direction}.npz'

        np.savez(
            file_path, 
            W=W_top,
            vchans=vchans_dir,
            dE_array=dE_array_dir,
            direction=direction,
            times_ms=epochs_vis.times * 1000
        )