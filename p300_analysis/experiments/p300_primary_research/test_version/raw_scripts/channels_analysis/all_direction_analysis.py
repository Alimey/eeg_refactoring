import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import CCA
from scipy.signal import welch

import pickle
import json


#######################
# Старый код для TRCA #
#######################

def trca_fit(epochs_data):
    """
    Fit TRCA spatial filters.
    Input:
      epochs_data: ndarray, shape (n_trials, n_channels, n_times)
    Returns:
      W: ndarray (n_channels, n_components) spatial filters (columns are filters)
      eigenvals: ndarray (n_components,) eigenvalues sorted descending
      S, Q: matrices used in TRCA (for reference)
    Notes:
      - We compute S = sum_{i != j} X_i X_j^T (inter-trial covariance)
      - Q = sum_k X_k X_k^T (sum of within-trial covariance)
      - Solve generalized eigenproblem S w = lambda Q w by computing pinv(Q) @ S
    """
    X = epochs_data  # alias
    n_trials, n_chan, n_times = X.shape

    # Center each trial in time (remove temporal mean per channel/trial)
    Xc = X - X.mean(axis=2, keepdims=True)

    # Compute S = sum_{i != j} X_i X_j^T
    S = np.zeros((n_chan, n_chan))
    for i in range(n_trials):
        Xi = Xc[i]
        for j in range(i + 1, n_trials):
            Xj = Xc[j]
            S += Xi @ Xj.T + Xj @ Xi.T  # add both symmetric parts

    # Compute Q = sum_k X_k X_k^T
    Q = np.zeros((n_chan, n_chan))
    for k in range(n_trials):
        Xk = Xc[k]
        Q += Xk @ Xk.T

    # Regularize Q slightly to avoid singularity
    reg = 1e-6 * np.trace(Q) / n_chan
    Q_reg = Q + reg * np.eye(n_chan)

    # Solve generalized eigenproblem by eigen-decomposition of pinv(Q) @ S
    # This gives columns of W as eigenvectors
    try:
        # prefer np.linalg.eig (general approach)
        M = np.linalg.pinv(Q_reg) @ S
        eigenvals, eigenvecs = np.linalg.eig(M)
    except np.linalg.LinAlgError:
        raise RuntimeError("Eigen decomposition failed. Check input data / regularization.")

    # Sort eigenvectors by descending eigenvalue (real parts)
    idx = np.argsort(np.real(eigenvals))[::-1]
    eigenvals = np.real(eigenvals[idx])
    eigenvecs = np.real(eigenvecs[:, idx])

    W = eigenvecs  # columns are spatial filters
    return W, eigenvals, S, Q_reg


def trca_patterns(epochs_data, W):
    """
    Estimate forward patterns for each TRCA component (sensor space maps).
    Using the regression formula: a = sum_k X_k y_k^T / sum_k y_k y_k^T,
    where y_k = w^T X_k is component time series for trial k.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components) spatial filters
    Returns:
      patterns: (n_chan, n_components) forward patterns (maps)
    """
    X = epochs_data
    n_trials, n_chan, n_times = X.shape
    n_components = W.shape[1]
    patterns = np.zeros((n_chan, n_components))

    for c in range(n_components):
        w = W[:, c:c+1]  # (n_chan, 1)
        num = np.zeros((n_chan, 1))
        den = 0.0
        for k in range(n_trials):
            Xk = X[k]  # (n_chan, n_times)
            yk = (w.T @ Xk)[0]  # (n_times,)
            num += (Xk @ yk[:, None])  # (n_chan, 1) accumulate Xk * yk
            den += (yk @ yk)  # scalar
        if den == 0:
            patterns[:, c] = 0.0
        else:
            a = (num / den).ravel()
            patterns[:, c] = a
    return patterns


def trca_project_trials(epochs_data, W):
    """
    Project raw trials using TRCA filters.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components)
    Returns:
      proj: (n_components, n_trials, n_times) projected time series
    """
    X = epochs_data
    n_trials = X.shape[0]
    n_components = W.shape[1]
    n_times = X.shape[2]
    proj = np.zeros((n_components, n_trials, n_times))
    for k in range(n_trials):
        proj[:, k, :] = W.T @ X[k]
    return proj


def main_process(channels_list, src: str, save_path: str):
    """
    Функция для обучения модели TRCA на всех направлениях, заданном списке каналов и источнике данных.
    Модель сохраняется в указанную папку для вывода.

    Parameters:
        src: folder with records data
        save_path: where to save model 'FOLDER_PATH/FILE_NAME.npy'
    """

    #########################
    # Загрузка и фильтрация #
    #########################
    raw = mne.io.read_raw_bdf(f'{src}/rec.bdf', preload = True)

    raw.pick(channels_list)

    raw.filter(2.0,40.0)
    raw.notch_filter([50.0,100.0,150.0,200.0])

    df_contrasts = pd.read_csv(f'{src}/P300_measured_contrasts.csv')

    with open(f'{src}/timestamps.json', 'r', encoding='utf-8') as f:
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
        save_path, 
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
