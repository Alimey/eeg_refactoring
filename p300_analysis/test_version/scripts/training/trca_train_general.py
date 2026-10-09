'''

Скрипт для получения модели TRCA, обученной на всех эпохах.

TRCA_model:
    → W: веса наилучшей корреляции
    → vchans: виртуальные каналы эпох
    → dE_array: вектор контрастов эпох
    → times_ms: временные отсчеты (начало эпох) в мс

'''


import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import CCA
from scipy.signal import welch

import pickle
import json

from utils.trca import *


#########################
# Загрузка и фильтрация #
#########################
raw = mne.io.read_raw_bdf('data/2026_08_03/rec.bdf', preload = True)

raw.filter(2.0,40.0)
raw.notch_filter([50.0,100.0,150.0,200.0])

df_contrasts = pd.read_csv('data/2026_08_03/P300_measured_contrasts.csv')

with open('data/2026_08_03/timestamps.json', 'r', encoding='utf-8') as f:
    timestamps_json = json.load(f)

timestamps = pd.DataFrame(timestamps_json)

###################
# Разметка данных #
###################

# Получаем события из файла данных ЭЭГ
all_events = mne.events_from_annotations(raw)

# Берем только метки смены стимула
events = all_events[0][all_events[0][:, 2] == 1]

# Частота дискретизации
sfreq = raw.info['sfreq']

# Нарезаем на эпохи сигнал ЭЭГ

epochs_vis = mne.Epochs(
    raw, 
    events=events, 
    tmin=-0.2, 
    tmax=0.8, 
    baseline=(-0.2, 0),
    preload=True
)

epochs_trca = epochs_vis.copy().crop(tmin=0.0, tmax=0.6)

# Соотносим эпохи и контрасты по временным меткам

eeg_event_times_sec = events[:, 0] / sfreq * 1000 # ms

matched_dE = []

for t_eeg in eeg_event_times_sec:
    diffs = np.abs(timestamps['timestamp'].values - t_eeg)
    best_idx = np.argmin(diffs)
    
    matched_dE.append(timestamps.iloc[best_idx]['dE'])

dE_array = np.array(matched_dE)

###############################
# Обучаем TRCA на всех эпохах #
###############################

X_train = epochs_trca.get_data()

# Обучаем trca
W, eigvals, S, Q = trca_fit(X_train)

W_best = W[:, :1]
X_vis = epochs_vis.get_data()

# Получаем список виртуальных каналов для каждой эпохи
vchans = trca_project_trials(X_vis, W_best)[0]

# Сохраняем, так как долго обучается
np.savez(
    'trca_trained_model_data/general_models/trca_trained_model_4.npz', 
    W=W,
    vchans=vchans, 
    dE_array=dE_array,
    times_ms=epochs_vis.times * 1000
)

########################################################
# Группировка виртуального канала по dE и построение ВП #
########################################################

# Временная ось в миллисекундах для эпох
times_ms = epochs_vis.times * 1000

# Находим все уникальные контрасты (пропускаем NaN и 0, если 0 - это фоновый reference)
unique_dE = sorted(np.unique(dE_array[~np.isnan(dE_array)]))

plt.figure(figsize=(10, 6))

for de in unique_dE:
    if de == 0:
        continue  # Пропускаем фоновый уровень контраста
        
    # Маска эпох, соответствующих текущему уровню dE
    mask = (dE_array == de)
    
    # Берем виртуальные сигналы для текущего dE и усредняем по эпохам
    evoked_de = vchans[mask].mean(axis=0) * 1e6  # Переводим в мкВ
    
    # Строим график ВП
    plt.plot(times_ms, evoked_de, label=f'dE = {de}', linewidth=2)

plt.axvline(0, color='k', linestyle='--', alpha=0.7, label='Смена стимула (0 мс)')
plt.xlabel('Время (мс)')
plt.ylabel('Амплитуда TRCA (мкВ)')
plt.title('Вызванные потенциалы (ВП) для разных контрастов (TRCA)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
