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
ch_set = CHANNEL_SETS[1]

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
# Построение графиков (4 сабплота)       #
#########################################

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, direction in enumerate(DIRECTIONS):
    ax = axes[idx]
    subject_amps = {}

    for folder_name in subject_folders:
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

        # 1. Коррекция базовой линии для всех триалов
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

            # 3. Поиск времени пика с учетом полярности
            if is_negative_peak:
                peak_idx_in_window = np.argmin(sig_window)
            else:
                peak_idx_in_window = np.argmax(sig_window)

            peak_time = search_times[peak_idx_in_window]

            # 4. Расчет средней амплитуды в плавающем окне ±25 мс вокруг найденного пика
            peak_window_mask = (times_ms >= peak_time - 25) & (times_ms <= peak_time + 25)
            amp_val = np.mean(erp_de[peak_window_mask])

            # Берем модуль, чтобы рост отклика всегда увеличивал значение
            raw_amps[de] = abs(amp_val)

        subject_amps[folder_name] = raw_amps

    contrasts = []
    means = []
    stds = []

    for de in DE_LIST:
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

    ax.errorbar(
        contrasts,
        means,
        yerr=3 * stds,
        fmt='o-',
        color='blue',
        ecolor='red',
        capsize=4,
        capthick=1.5,
        label='Среднее ± 3σ'
    )

    ax.set_title(f'Направление: {direction}\nPearson r = {r_val:.3f} (p = {p_val:.3e})')
    ax.set_xlabel('Контраст')
    ax.set_ylabel('Амплитуда пика')
    ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plot_path = save_dir / 'contrast_vs_adaptive_peak.png'
plt.savefig(plot_path, dpi=300)
plt.show()