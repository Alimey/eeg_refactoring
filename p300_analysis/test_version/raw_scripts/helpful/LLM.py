import numpy as np
import pandas as pd
import json
import mne
import matplotlib.pyplot as plt

def process_eeg_p300(bdf_path, csv_path, json_path=None):
    # -------------------------------------------------------------------------
    # 1. Загрузка данных
    # -------------------------------------------------------------------------
    print("Loading EEG BDF file...")
    # Read BioSemi BDF file; eog/emg status channels are automatically parsed
    raw = mne.io.read_raw_bdf(bdf_path, preload=True)
    
    # Загружаем CSV с измерением контрастов (P300_measured_contrasts.csv)
    df_contrasts = pd.read_csv(csv_path)
    
    # -------------------------------------------------------------------------
    # 2. Фильтрация и предобработка ЭЭГ
    # -------------------------------------------------------------------------
    # Установка монтирования (стандартное BioSemi 64/32)
    montage = mne.channels.make_standard_montage('standard_1020')
    
    # Очистка имен каналов от возможной лишней пунктуации
    raw.rename_channels(lambda x: x.strip('.'))
    raw.set_montage(montage, on_missing='ignore')
    
    # Полосовая фильтрация для P300 (обычно 0.5 - 30 Гц)
    raw.filter(l_freq=0.5, h_freq=30.0, fir_design='firwin')
    
    # Нотч-фильтр для сетевой наводки (50 Гц)
    raw.notch_filter(freqs=50.0, fir_design='firwin')

    # -------------------------------------------------------------------------
    # 3. Синхронизация событий (Triggers / Events)
    # -------------------------------------------------------------------------
    # Выделение цифровых триггеров из канала STATUS (BioSemi)
    events = mne.find_events(raw, stim_channel='STATUS', uint_cast=True, consecutive=True)
    
    print(f"Found {len(events)} trigger events in BDF.")
    print(f"Total contrast entries in CSV: {len(df_contrasts)}")
    
    # Создание аннотаций/метаданных на основе dE (дельта E контраста) из CSV
    # Если количество событий совпадает с количеством строк в CSV:
    if len(events) == len(df_contrasts):
        # Группируем контрасты на категории (например, 'high_de', 'low_de', 'subthreshold')
        # Либо привязываем значение dE напрямую в столбцы Metadata
        metadata = df_contrasts.copy()
        
        # Разделим по медиане или уникальным шагам dE
        median_de = metadata['dE'].median()
        metadata['contrast_level'] = np.where(metadata['dE'] >= median_de, 'high_dE', 'low_dE')
    else:
        print("Warning: Event count in BDF doesn't match CSV rows directly. Alignment required.")
        metadata = None

    # -------------------------------------------------------------------------
    # 4. Выделение эпох (Epoching) вокруг стимулов
    # -------------------------------------------------------------------------
    # Временной интервал: от -200 мс до +800 мс от момента предъявления стимула
    tmin, tmax = -0.2, 0.8
    baseline = (-0.2, 0) # Базовая линия для коррекции (200 мс до стимула)
    
    # Каналы, наиболее важные для P300 (теменные и теменно-затылочные)
    p300_channels = ['Pz', 'Cz', 'Oz', 'P3', 'P4']
    valid_channels = [ch for ch in p300_channels if ch in raw.ch_names]

    epochs = mne.Epochs(
        raw, 
        events=events, 
        tmin=tmin, 
        tmax=tmax, 
        baseline=baseline,
        metadata=metadata,
        reject=dict(eeg=150e-6), # Порог отбраковки явных пиковых артефактов (150 мкВ)
        preload=True
    )

    print(f"Retained {len(epochs)} clean epochs after artifact rejection.")

    # -------------------------------------------------------------------------
    # 5. Усреднение вызванных потенциалов (ERP)
    # -------------------------------------------------------------------------
    if metadata is not None:
        evoked_high = epochs['contrast_level == "high_dE"'].average()
        evoked_low = epochs['contrast_level == "low_dE"'].average()

        # Визуализация волны P300 на ключевых электродах
        fig, ax = plt.subplots(figsize=(10, 6))
        
        target_ch = 'Pz' if 'Pz' in valid_channels else valid_channels[0]
        
        times = evoked_high.times * 1000 # переводим в миллисекунды
        
        ax.plot(times, evoked_high.get_data(picks=target_ch)[0] * 1e6, label='High Contrast (dE)', color='tab:red', linewidth=2)
        ax.plot(times, evoked_low.get_data(picks=target_ch)[0] * 1e6, label='Low Contrast (dE)', color='tab:blue', linewidth=2)
        
        ax.axvline(0, color='black', linestyle='--', label='Stimulus Onset')
        ax.axvspan(280, 450, color='yellow', alpha=0.3, label='P300 Window (280-450 ms)')
        
        ax.set_title(f'P300 Waveform Comparison at Channel {target_ch}')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Amplitude (µV)')
        ax.legend()
        ax.grid(True)
        plt.show()
        
        # Топографическая карта распределения P300 по скальпу
        evoked_high.plot_topomap(times=[0.350], average=0.050, title="Topomap P300 (High dE @ ~350ms)")

    return epochs

# --- Пример запуска (укажите ваши имена файлов): ---
epochs = process_eeg_p300("NeoRec_2026-07-24_13-49-51.bdf", "P300_measured_contrasts.csv", "answers.json")