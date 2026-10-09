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

ch_set = CHANNEL_SETS[1]

MODEL_FOLDER = Path('trca_trained_model_data/main')
OUTPUT_BASE_DIR = Path('results/main/combined')
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

########################################################
# 1. Построение отдельных 4 сабплотов (для CENTER = 0) #
########################################################

CENTER = 0
subject_folders_center0 = DATA_FOLDERS_DICT[CENTER]
save_dir_c0 = Path(f'results/main/center_{CENTER}') / f'channel_set_{ch_set}'
save_dir_c0.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, direction in enumerate(DIRECTIONS):
    ax = axes[idx]
    subject_amps = {}

    for folder_name in subject_folders_center0:
        file_path = (
            MODEL_FOLDER
            / f'center_{CENTER}'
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
        search_mask = (times_ms >= 250) & (times_ms <= 600)
        search_times = times_ms[search_mask]

        vchans_base = vchans - np.mean(vchans[:, baseline_mask], axis=1, keepdims=True)
        raw_amps = {}

        for de in DE_LIST:
            if de == 0:
                continue

            mask = (dE_array == de)
            if not np.any(mask):
                continue

            erp_de = vchans_base[mask].mean(axis=0)
            sig_window = erp_de[search_mask]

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

    for de in DE_LIST:
        de_amps = [
            subject_amps[person][de] 
            for person in subject_folders_center0 
            if person in subject_amps and de in subject_amps[person]
        ]

        if not de_amps:
            continue

        contrasts.append(de)
        means.append(np.mean(de_amps))
        stds.append(np.std(de_amps))

        ax.scatter([de] * len(de_amps), de_amps, color='gray', alpha=0.6, s=30, zorder=3)

    contrasts = np.array(contrasts)
    means = np.array(means)
    stds = np.array(stds)

    r_val, p_val = pearsonr(contrasts, means)

    ax.errorbar(
        contrasts,
        means,
        yerr=3 * stds,
        fmt='o-',
        color='blue',
        ecolor='red',
        capsize=4,
        capthick=1.5,
        zorder=2,
        label='Среднее ± 3σ'
    )

    ax.set_title(f'Направление: {direction}\nPearson r = {r_val:.3f} (p = {p_val:.3e})')
    ax.set_xlabel('Контраст')
    ax.set_ylabel('Амплитуда пика')
    ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plot_path_c0 = save_dir_c0 / 'contrast_vs_adaptive_peak_3.png'
plt.savefig(plot_path_c0, dpi=300)
plt.show()

#################################################################
# 2. Объединенный scatter plot (по всем центрам и направлениям) #
#################################################################

combined_amps = {de: [] for de in DE_LIST}

for center_id, subject_folders in DATA_FOLDERS_DICT.items():
    for direction in DIRECTIONS:
        for folder_name in subject_folders:
            file_path = (
                MODEL_FOLDER
                / f'center_{center_id}'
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
            search_mask = (times_ms >= 250) & (times_ms <= 600)
            search_times = times_ms[search_mask]

            vchans_base = vchans - np.mean(vchans[:, baseline_mask], axis=1, keepdims=True)

            for de in DE_LIST:
                if de == 0:
                    continue

                mask = (dE_array == de)
                if not np.any(mask):
                    continue

                erp_de = vchans_base[mask].mean(axis=0)
                sig_window = erp_de[search_mask]

                is_negative_peak = abs(np.max(sig_window)) < abs(np.min(sig_window))

                if is_negative_peak:
                    peak_idx_in_window = np.argmin(sig_window)
                else:
                    peak_idx_in_window = np.argmax(sig_window)

                peak_time = search_times[peak_idx_in_window]
                peak_window_mask = (times_ms >= peak_time - 25) & (times_ms <= peak_time + 25)
                amp_val = np.mean(erp_de[peak_window_mask])

                combined_amps[de].append(abs(amp_val))

fig, ax = plt.subplots(figsize=(8, 6))

comb_contrasts = []
comb_means = []
comb_stds = []

for de in DE_LIST:
    de_vals = combined_amps[de]
    if not de_vals:
        continue

    comb_contrasts.append(de)
    comb_means.append(np.mean(de_vals))
    comb_stds.append(np.std(de_vals))

    # Скаттер всех точек по всем центрам и направлениям
    ax.scatter(
        [de] * len(de_vals), 
        de_vals, 
        color='gray', 
        alpha=0.4, 
        s=25, 
        zorder=3,
        label='Данные (все центры и направления)' if de == DE_LIST[0] else ""
    )

comb_contrasts = np.array(comb_contrasts)
comb_means = np.array(comb_means)
comb_stds = np.array(comb_stds)

r_comb, p_comb = pearsonr(comb_contrasts, comb_means)

ax.errorbar(
    comb_contrasts,
    comb_means,
    yerr=3 * comb_stds,
    fmt='o-',
    color='blue',
    ecolor='red',
    capsize=4,
    capthick=1.5,
    zorder=2,
    label='Среднее ± 3σ'
)

ax.set_title(f'Объединенные данные (Центры 0 и 1, Все направления)\nPearson r = {r_comb:.3f} (p = {p_comb:.3e})')
ax.set_xlabel('Контраст')
ax.set_ylabel('Амплитуда пика')
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

plt.tight_layout()
plot_path_combined = OUTPUT_BASE_DIR / f'combined_centers_directions_chset_{ch_set}.png'
plt.savefig(plot_path_combined, dpi=300)
plt.show()