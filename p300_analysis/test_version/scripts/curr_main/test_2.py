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
# 1. ОБРАБОТКА ДАННЫХ                   #
#########################################

def process_data(model_folder, center, ch_set, subject_folders, directions, de_list):
    results = {}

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

            ### painting
            fig, axes = plt.subplots(2, 3, figsize=(12, 6))
            axes = axes.flatten()
            fig.suptitle(f'person: {folder_name}')

            de_idx = 0
            ###

            for de in de_list:

                mask = (dE_array == de)

                erp_de = vchans_base[mask].mean(axis=0)
                sig_window = erp_de[search_mask]

                ### painting
                axes[de_idx].plot(search_times, sig_window)
                axes[de_idx].set_title(f'de: {de}, direction: {direction}')
                axes[de_idx].grid(True)

                de_idx += 1
                ###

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

            ### painting
            plt.show()
            ###

        contrasts = []
        means = []
        stds = []

        for de in de_list:
            de_amps = [
                subject_amps[person][de] for person in subject_folders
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

    return results


#########################################
# 2. ПОСТРОЕНИЕ ГРАФИКОВ                #
#########################################

def plot_results(results, directions, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, direction in enumerate(directions):
        ax = axes[idx]
        res = results[direction]

        ax.errorbar(
            res['contrasts'],
            res['means'],
            yerr=3 * res['stds'],
            fmt='o-',
            color='blue',
            ecolor='red',
            capsize=4,
            capthick=1.5,
            label='Среднее ± 3σ'
        )

        ax.set_title(f"Направление: {direction}\nPearson r = {res['r_val']:.3f} (p = {res['p_val']:.3e})")
        ax.set_xlabel('Контраст')
        ax.set_ylabel('Амплитуда пика')
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


#########################################
# ИСПОЛНЕНИЕ                            #
#########################################

processed_data = process_data(
    model_folder=MODEL_FOLDER,
    center=CENTER,
    ch_set=ch_set,
    subject_folders=subject_folders,
    directions=DIRECTIONS,
    de_list=DE_LIST
)

plot_path = save_dir / 'contrast_vs_adaptive_peak.png'