from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import mne
import pandas as pd
import json
import os

from utils.trca import *

##########################
# Настройка конфигурации #
##########################

DIRECTIONS = ['-a', '-b', '+a', '+b']
CHANNEL_SETS = list(range(1, 7))  # [1, 2, 3, 4, 5, 6]

MODEL_FOLDER = Path('trca_trained_model_data/')
OUTPUT_BASE_DIR = Path('results/main/averaged_by_humans/')

N_PEOPLE = 3
PEOPLE_DIRS = [
    Path('dir_2026_07_24/'),
    Path('dir_2026_07_31_1/'),
    Path('dir_2026_07_31_2/'),
]

#########################################
# Основной цикл по каналам и направлениям #
#########################################

for ch_set in CHANNEL_SETS:
    save_dir = OUTPUT_BASE_DIR / f'channel_set_{ch_set}'
    save_dir.mkdir(parents=True, exist_ok=True)

    for direction in DIRECTIONS:
        
        # 1. Загрузка моделей
        models = []
        skip_direction = False

        for i in range(N_PEOPLE):
            file_path = (
                MODEL_FOLDER
                / f'channel_set_{ch_set}'
                / PEOPLE_DIRS[i]
                / f'trca_model_dir_{direction}.npz'
            )
            
            if not file_path.exists():
                print(f'⚠️ Файл не найден: {file_path}')
                skip_direction = True
                break

            model = np.load(file_path)
            models.append(model)

        if skip_direction:
            continue

        # 2. Распаковка моделей
        people = {}
        for person_nb in range(N_PEOPLE):
            data = models[person_nb]

            vchans = data['vchans'][0]   # Первая компонента
            dE_array = data['dE_array']
            times_ms = data['times_ms']

            people[f'person_{person_nb}'] = [vchans, dE_array, times_ms]

        # 3. Собираем эпохи по контрастам
        unique_dE = sorted(
            np.unique(people['person_0'][1][~np.isnan(people['person_0'][1])])
        )

        dE_erp = {}

        for de in unique_dE:
            if de == 0:
                continue

            vchans_de_lst = []

            for person_name, person_data in people.items():
                vchans = person_data[0]
                dE_array = person_data[1]

                mask = (dE_array == de)

                if np.any(mask):
                    vchan_de = vchans[mask].mean(axis=0)
                    vchans_de_lst.append(vchan_de)

            if vchans_de_lst:
                dE_erp[de] = np.mean(np.array(vchans_de_lst), axis=0)

        # ----------------------------------------------------
        # 4. Построение и сохранение графика ERP
        # ----------------------------------------------------
        plt.figure(figsize=(10, 6))

        for de, erp_wave in dE_erp.items():
            plt.plot(times_ms, erp_wave, label=f'dE = {de}', linewidth=2)

        plt.axvline(
            0, color='k', linestyle='--', alpha=0.7, label='Смена стимула (0 мс)'
        )

        plt.xlabel('Время (мс)', fontsize=11)
        plt.ylabel('Амплитуда TRCA (мкВ)', fontsize=11)
        plt.title(
            f'Усредненный ERP по людям (N={N_PEOPLE})\n'
            f'Направление: {direction} | Набор каналов: #{ch_set}',
            fontsize=12,
            fontweight='bold',
        )

        plt.legend(title='Уровень контраста (dE)', loc='upper right')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()

        erp_save_path = save_dir / f'dir_{direction}.png'
        plt.savefig(erp_save_path, dpi=300)
        plt.close()

        # ----------------------------------------------------
        # 5. Расчет и построение графика SNR vs Contrast (dE)
        # ----------------------------------------------------
        baseline_mask = times_ms < 0
        signal_mask = times_ms >= 0

        dE_list = []
        snr_list = []

        for de, erp_wave in dE_erp.items():
            # Шум: стандартное отклонение на базовой линии (t < 0 мс)
            noise_std = np.std(erp_wave[baseline_mask])
            
            # Сигнал: максимальная абсолютная амплитуда после стимула (t >= 0 мс)
            signal_peak = np.max(np.abs(erp_wave[signal_mask]))

            # Расчет SNR (отношение амплитуд)
            snr = signal_peak / noise_std if noise_std > 0 else 0.0

            dE_list.append(de)
            snr_list.append(snr)

        plt.figure(figsize=(8, 5))
        plt.plot(
            dE_list, 
            snr_list, 
            marker='o', 
            linewidth=2, 
            markersize=7, 
            color='#1f77b4', 
            linestyle='-'
        )

        plt.xlabel('Уровень контраста (dE)', fontsize=11)
        plt.ylabel('SNR (сигнал / шум)', fontsize=11)
        plt.title(
            f'Зависимость SNR от контраста (dE)\n'
            f'Направление: {direction} | Набор каналов: #{ch_set}',
            fontsize=12,
            fontweight='bold',
        )

        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()

        snr_save_path = save_dir / f'snr_dir_{direction}.png'
        plt.savefig(snr_save_path, dpi=300)
        plt.close()

        print(f'Сохранены графики для {direction} (set {ch_set}): ERP и SNR')