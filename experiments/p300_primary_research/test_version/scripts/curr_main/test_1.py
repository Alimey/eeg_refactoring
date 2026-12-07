from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from utils.trca import *

##########################
# Настройка конфигурации #
##########################

DIRECTIONS = ['-a', '-b', '+a', '+b']
CHANNEL_SETS = list(range(1, 7))
DE_LIST = [3, 6, 9, 12, 15]

CENTER = 0
ch_set = CHANNEL_SETS[5]

MODEL_FOLDER = Path('trca_trained_model_data/main')
OUTPUT_BASE_DIR = Path(f'results/main/center_{CENTER}')

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

subject_folders = DATA_FOLDERS_DICT[CENTER]

save_dir = OUTPUT_BASE_DIR / f'channel_set_{ch_set}'
save_dir.mkdir(parents=True, exist_ok=True)


#########################################
# 1. ОБРАБОТКА И СБОР ERP               #
#########################################

def process_data(model_folder, center, ch_set, subject_folders, directions, de_list):
    results = {}
    
    # erp_data[de][direction][folder_name] = (times_ms, erp_de)
    erp_data = {de: {dir_: {} for dir_ in directions} for de in de_list}

    for direction in directions:
        subject_amps = {}

        for folder_name in subject_folders:
            file_path = (
                model_folder
                / f'center_{center}'
                / f'channel_set_{ch_set}'
                / folder_name
                / f'trca_model_dir_{direction}.npz'
            )

            if not file_path.exists():
                continue

            data = np.load(file_path)
            vchans = data['vchans']
            if vchans.ndim == 3:
                vchans = vchans[0]

            dE_array = data['dE_array']
            times_ms = data['times_ms']

            baseline_mask = (times_ms >= -200) & (times_ms <= 0)
            search_mask = (times_ms >= 200) & (times_ms <= 500)
            search_times = times_ms[search_mask]

            vchans_base = vchans - np.mean(vchans[:, baseline_mask], axis=1, keepdims=True)

            raw_amps = {}

            for de in de_list:
                mask = (dE_array == de)
                if not np.any(mask):
                    continue

                erp_de = vchans_base[mask].mean(axis=0)
                sig_window = erp_de[search_mask]

                # Сохраняем ERP для построенния
                erp_data[de][direction][folder_name] = (times_ms, erp_de)

                is_negative_peak = abs(np.max(sig_window)) < abs(np.min(sig_window))

                if is_negative_peak:
                    peak_idx_in_window = np.argmin(sig_window)
                else:
                    peak_idx_in_window = np.argmax(sig_window)

                peak_time = search_times[peak_idx_in_window]

                peak_window_mask = (times_ms >= peak_time - 25) & (times_ms <= peak_time + 25)
                amp_val = np.mean(erp_de[peak_window_mask])

                raw_amps[de] = abs(amp_val)

            subject_amps[folder_name] = raw_amps

        contrasts = []
        means = []
        stds = []

        for de in de_list:
            de_amps = [
                subject_amps[person][de] for person in subject_folders if de in subject_amps[person]
            ]

            contrasts.append(de)
            means.append(np.mean(de_amps))
            stds.append(np.std(de_amps))

        contrasts = np.array(contrasts)
        means = np.array(means)
        stds = np.array(stds)

        r_val, p_val = pearsonr(contrasts, means)

        results[direction] = {
            'contrasts': contrasts,
            'means': means,
            'stds': stds,
            'r_val': r_val,
            'p_val': p_val
        }

    return results, erp_data


#########################################
# 2. ПООЧЕРЕДНЫЙ ВЫВОД (ПО КОНТРАСТАМ)  #
#########################################

def plot_erps_per_de(erp_data, directions, de_list, save_dir):
    """
    Создает и показывает холст 2x2 (4 направления) для КАЖДОГО контраста по очереди.
    """
    for de in de_list:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
        axes = axes.flatten()

        fig.suptitle(f'ERP для контраста (de): {de}', fontsize=16)

        for idx, direction in enumerate(directions):
            ax = axes[idx]
            ax.set_title(f'Направление: {direction}')

            # Отрисовка ERP для каждого человека
            for folder_name, (times_ms, erp_de) in erp_data[de][direction].items():
                ax.plot(times_ms, erp_de, label=folder_name, alpha=0.8)

            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_xlabel('Время (мс)')
            ax.set_ylabel('Амплитуда')

            # Подписываем линии (легенда) на каждом сабплоте
            ax.legend(title='Человек', loc='upper right', fontsize=8)

        plt.tight_layout()
        fig.subplots_adjust(top=0.90)

        # Сохранение и отображение для каждого контраста
        plot_path = save_dir / f'erp_contrast_{de}.png'
        plt.savefig(plot_path, dpi=300)
        plt.show()


#########################################
# ИСПОЛНЕНИЕ                            #
#########################################

processed_data, erp_data = process_data(
    model_folder=MODEL_FOLDER,
    center=CENTER,
    ch_set=ch_set,
    subject_folders=subject_folders,
    directions=DIRECTIONS,
    de_list=DE_LIST
)

# Вызов поочередной отрисовки
plot_erps_per_de(erp_data, DIRECTIONS, DE_LIST, save_dir)