import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats  # Модуль для расчета SEM и t-распределения

results = []

# Цикл по всем 3 моделям
for numb in range(1, 5):
    data = np.load(f'trca_trained_model_data/general_models/trca_trained_model_{numb}.npz')
    
    times_ms = data["times_ms"]
    dE_array = data['dE_array']
    vchans = data['vchans']
    unique_dE = np.unique(dE_array)

    # Окно P300 (100–400 мс)
    p300_window = (times_ms >= 100) & (times_ms <= 400)

    # Перебираем контрасты
    for de in unique_dE:
        if de == 0:
            continue
        
        mask = (dE_array == de)
        epochs_de = vchans[mask]
        
        if epochs_de.size == 0:
            continue
        
        # Перевод в мкВ при необходимости
        if np.max(np.abs(epochs_de)) < 1e-3:
            epochs_de = epochs_de * 1e6
        
        # 1. Вырезаем окно P300 для всех эпох заданного контраста (n_epochs, n_samples)
        p300_signals = epochs_de[:, p300_window]
        
        if p300_signals.size == 0:
            continue
        
        n_epochs = p300_signals.shape[0]
        
        # 2. Считаем вызванный потенциал (усредненный сигнал) для заданного контраста
        evoked_signal = p300_signals.mean(axis=0)
        
        # 3. Находим пик усредненного сигнала
        peak_evoked = np.max(evoked_signal)
        
        # --- ВАРИАНТ А: 95% CI в точке времени пика усредненного VEP ---
        peak_time_idx = np.argmax(evoked_signal)  # индекс времени пика
        amps_at_peak = p300_signals[:, peak_time_idx]
        
        # Расчет SEM и полуширины 95% CI через t-критерий
        sem_at_peak = stats.sem(amps_at_peak)
        ci95_at_peak = sem_at_peak * stats.t.ppf((1 + 0.95) / 2.0, df=n_epochs - 1)
        
        # --- ВАРИАНТ Б: 95% CI для собственных максимумов каждой эпохи ---
        epoch_maxes = np.max(p300_signals, axis=1)
        
        sem_epoch_maxes = stats.sem(epoch_maxes)
        ci95_epoch_maxes = sem_epoch_maxes * stats.t.ppf((1 + 0.95) / 2.0, df=n_epochs - 1)
        
        results.append({
            'Model': f'Модель {numb}',
            'dE': de,
            'P300_Evoked_Peak': peak_evoked,
            'CI95_at_peak': ci95_at_peak,           # 95% CI (Вариант А)
            'CI95_epoch_maxes': ci95_epoch_maxes    # 95% CI (Вариант Б)
        })

df_metrics = pd.DataFrame(results)

# --- ОТРИСОВКА ---
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(10, 6))

colors = sns.color_palette("tab10", 4)
models = df_metrics['Model'].unique()

for i, model_name in enumerate(models):
    df_mod = df_metrics[df_metrics['Model'] == model_name]
    
    # Отрисовка графика с 95% Доверительным Интервалом
    ax.errorbar(
        x=df_mod['dE'],
        y=df_mod['P300_Evoked_Peak'],        # ЦЕНТР: Пик усредненного VEP
        # yerr=df_mod['CI95_at_peak'],       # РАЗБРОС: 95% CI (Вариант А)
        yerr=df_mod['CI95_epoch_maxes'],     # РАЗБРОС: 95% CI (Вариант Б)
        label=model_name,
        fmt='-o',
        linewidth=2,
        capsize=4,
        color=colors[i]
    )

ax.set_title('Пиковая амплитуда усредненного VEP (P300) с 95% CI', fontsize=12, fontweight='bold')
ax.set_xlabel('Цветовой контраст (dE)', fontsize=11)
ax.set_ylabel('Амплитуда (мкВ)', fontsize=11)
ax.legend(title='Модели')

plt.tight_layout()
plt.show()