'''

Скрипт для получения моделей TRCA, обученных на эпохах конкретного направления (4 шт)

TRCA_dir_model:
    → W: полная матрица весов
    → W_top4: первые 4 компоненты весов
    → vchans: проекции на первые 4 компоненты весов (4, n_trials, n_times)
    → dE_array: вектор контрастов для эпох
    → direction: направление для этой модели
    → times_ms: временные отсчеты (начало эпох) в мс

'''


import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import json
import os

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

# Соотносим эпохи и направления, контрасты по временным меткам
eeg_event_times_sec = raw.times[events[:, 0] - raw.first_samp] * 1000

matched_dir = []
matched_dE = []

max_diff_ms = 100.0  # порог 100 мс
for t_eeg in eeg_event_times_sec:
    diffs = np.abs(timestamps['timestamp'].values - t_eeg)
    best_idx = np.argmin(diffs)

    if diffs[best_idx] < max_diff_ms:
        matched_dir.append(timestamps.iloc[best_idx]['direction'])
        matched_dE.append(timestamps.iloc[best_idx]['dE'])
    else:
        matched_dir.append(None)
        matched_dE.append(np.nan)

dE_array = np.array(matched_dE)
dir_array = np.array(matched_dir)

# Привязываем к эпохам направление и контраст
df_meta = pd.DataFrame({
    'direction': matched_dir,
    'dE': matched_dE,
    'eeg_time_ms': eeg_event_times_sec
})

epochs_vis.metadata = df_meta
epochs_trca.metadata = df_meta

##########################################
# Обучаем TRCA на эпохах по направлениям #
##########################################

output_dir = 'trca_trained_model_data/dir_2026_08_03'
unique_directions = np.unique([d for d in dir_array if d is not None and pd.notna(d)])

for direction in unique_directions:
    # Маска эпох для текущего направления
    dir_mask = (dir_array == direction)
    
    # Срез данных для обучения и проекции
    X_train_dir = epochs_trca[dir_mask].get_data()
    X_vis_dir = epochs_vis[dir_mask].get_data()
    
    # Обучаем TRCA
    W_dir, eigvals_dir, S_dir, Q_dir = trca_fit(X_train_dir)
    
    # Берем первые 4 компоненты
    W_top4 = W_dir[:, :4]
    
    # Проецируем эпохи на эти 4 фильтра
    # vchans_dir будет иметь размерность (4, n_trials, n_times)
    vchans_dir = trca_project_trials(X_vis_dir, W_top4)
    
    dE_array_dir = dE_array[dir_mask]
    
    # Путь к файлу
    file_path = os.path.join(output_dir, f'trca_model_dir_{direction}.npz')
    
    # Сохраняем модель и проекции
    np.savez(
        file_path, 
        W=W_dir,               # Полная матрица весов
        W_top4=W_top4,         # Веса первых 4 компонент
        vchans=vchans_dir,     # Проекции для первых 4 компонент (4, n_trials, n_times)
        dE_array=dE_array_dir, 
        direction=direction,
        times_ms=epochs_vis.times * 1000
    )


########################################################
# Построение ВП в ОТДЕЛЬНОМ ОКНЕ для каждого направления#
# Сетка 2x2 для лучшей читаемости                     #
########################################################

files = sorted([f for f in os.listdir(output_dir) if f.endswith('.npz')])

for file_name in files:
    file_path = os.path.join(output_dir, file_name)
    data = np.load(file_path)
    
    vchans = data['vchans']      # Shape: (4, n_trials, n_times)
    dE_array = data['dE_array']  
    
    # Безопасно достаем имя направления
    raw_dir = data['direction']
    direction = raw_dir.item() if hasattr(raw_dir, 'item') else raw_dir
    
    times_ms = data['times_ms']
    
    unique_dE = sorted(np.unique(dE_array[~np.isnan(dE_array)]))
    
    # Создаем ОТДЕЛЬНОЕ ОКНО С СЕТКОЙ 2x2
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    legend_handles = []
    axes_flat = axes.flatten()
    
    for comp_idx in range(4):
        ax = axes_flat[comp_idx]
        vchan_comp = vchans[comp_idx]
        
        for de in unique_dE:
            if de == 0:
                continue
                
            mask = (dE_array == de)
            evoked_de = vchan_comp[mask].mean(axis=0) * 1e6
            
            line, = ax.plot(times_ms, evoked_de, label=f'dE = {de}', linewidth=1.5)
            
            if comp_idx == 0:
                legend_handles.append(line)
        
        ax.axvline(0, color='k', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Компонента TRCA #{comp_idx}', fontsize=11, fontweight='bold')
        
        if comp_idx >= 2:
            ax.set_xlabel('Время (мс)', fontsize=10)
            
        if comp_idx % 2 == 0:
            ax.set_ylabel('Амплитуда (мкВ)', fontsize=10, fontweight='bold')

    # 1. Главный заголовок окна
    fig.suptitle(f'Направление движения: {direction}', fontsize=14, fontweight='bold', y=0.98)

    # 2. Легенда чуть ниже заголовка
    fig.legend(
        handles=legend_handles, 
        loc='upper center', 
        bbox_to_anchor=(0.5, 0.93), 
        ncol=len(legend_handles), 
        title='Уровни контраста (dE)',
        fontsize=9,
        title_fontsize=9
    )
    
    # 3. Оставляем 12% свободного места сверху (rect=[left, bottom, right, top])
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.show()
    