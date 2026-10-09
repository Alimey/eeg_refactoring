import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 0. НАСТРОЙКИ
# ==========================================
num_models = 6  # Количество моделей (от 1 до 6)
num_models = max(1, min(6, num_models))
model_ids = range(1, num_models + 1)

results = []
erp_data = {}  # Словарь для хранения усредненных временных рядов

# 1. Сбор данных по моделям и контрастам
for model_num in model_ids:
    file_path = f'trca_trained_model_data/channels_deletion/2026_07_31_1/trca_model_channels_{model_num}.npz'
    
    data = np.load(file_path)
    times_ms = data["times_ms"]
    vchans = data['vchans']

    # Извлекаем метки контрастов (проверьте имя ключа в вашем .npz!)
    contrasts = data['dE_array']

    unique_contrasts = np.unique(contrasts)
    unique_contrasts = unique_contrasts[~np.isnan(unique_contrasts)]
    unique_contrasts = unique_contrasts[~(unique_contrasts == 0)]

    # Окна времени
    signal_left_edge = 350
    signal_right_edge = 600
    signal_window = (times_ms >= signal_left_edge) & (times_ms <= signal_right_edge)   # Пик VEP / P300
    noise_window = (times_ms >= -200) & (times_ms <= 0)     # Предстимульный шум

    # Цикл по каждому контрасту внутри модели
    for contrast in unique_contrasts:
        # Маска эпох для текущего контраста
        mask = (contrasts == contrast)
        vchans_contrast = vchans[mask]

        # Усреднение эпох ТОЛЬКО текущего контраста
        evoked = vchans_contrast.mean(axis=0)

        # =========================================================================
        # ВЫРАВНИВАНИЕ ПОЛЯРНОСТИ (Polarity Alignment)
        # =========================================================================
        max_peak_idx = np.argmax(np.abs(evoked[signal_window]))
        max_peak_value = evoked[signal_window][max_peak_idx]

        if max_peak_value < 0:
            evoked = -evoked
        
        # Расчет сигнала и шума
        signal = np.mean(evoked[signal_window] ** 2)
        noise = np.mean(evoked[noise_window] ** 2)
        snr = signal / (noise + 1e-20)
        
        model_label = f'Модель {model_num}'
        
        results.append({
            'Model': model_label,
            'Contrast': contrast,
            'SNR': snr
        })
        
        # Сохраняем кривую для графика временных рядов
        erp_data[(model_label, contrast)] = evoked

df_results = pd.DataFrame(results)
unique_contrasts = np.sort(df_results['Contrast'].unique())

# =========================================================================
# 2. ПОСТРОЕНИЕ ВРЕМЕННЫХ РЯДОВ (ERP) (Раздельные холсты по 2 графика)
# =========================================================================
chunk_size = 2

# Разбиваем контрасты на группы по 2 штуки
contrast_chunks = [
    unique_contrasts[i : i + chunk_size]
    for i in range(0, len(unique_contrasts), chunk_size)
]

axes_labels = ['O', 'O,P', 'O,P,C', 'O,P,C,T', 'O,P,C,T,F', 'O,P,C,T,F,Fp']

for chunk_idx, chunk in enumerate(contrast_chunks):
    n_in_chunk = len(chunk)

    # Для каждой пары создаем отдельный крупный холст
    fig, axes = plt.subplots(
        1, n_in_chunk, figsize=(6.5 * n_in_chunk, 5), sharey=True
    )

    # Если в последней группе остался всего 1 контраст, оборачиваем ax в список
    if n_in_chunk == 1:
        axes = [axes]

    for ax, contrast in zip(axes, chunk):
        for model_num in model_ids:
            model_label = f'Модель {model_num}'
            evoked = erp_data[(model_label, contrast)]
            ax.plot(times_ms, evoked, label=axes_labels[model_num - 1], linewidth=1.8)

        # Оформление
        ax.axvline(
            0, color='black', linestyle='--', linewidth=1.2, label='Стимул'
        )
        ax.axvspan(-200, 0, color='red', alpha=0.08)
        ax.axvspan(signal_left_edge, signal_right_edge, color='green', alpha=0.08)
        ax.set_title(
            f'Контраст $\Delta E = {contrast}$', fontsize=13, fontweight='bold'
        )
        ax.set_xlabel('Время (мс)', fontsize=11)
        ax.set_ylabel('Амплитуда (В)', fontsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='upper right', title='Наборы электродов', fontsize=9)

    plt.suptitle(
        f'Вызванные потенциалы (ERP) для испытуемого 1 от 31.07.2026 (индекс центра 0)',
        fontsize=14,
        fontweight='bold',
    )
    plt.tight_layout()

    # Отображаем текущий холст
    plt.show()

# =========================================================================
# 3. ПОСТРОЕНИЕ ГРАФИКА SNR В ЗАВИСИМОСТИ ОТ КОНТРАСТА И МОДЕЛИ
# =========================================================================
sns.set_theme(style="whitegrid")
plt.figure(figsize=(9, 5.5))

# Линейный график динамики SNR (кривые порогов)
sns.lineplot(
    data=df_results,
    x='Contrast',
    y='SNR',
    hue='Model',
    marker='o',
    linewidth=2.2,
    markersize=8,
    palette='tab10'
)

plt.title('Зависимость SNR от контраста ($\Delta E$) для испытуемого 1 от 31.07.2026', fontsize=13, fontweight='bold')
plt.xlabel('Контраст ($\Delta E$)', fontsize=11)
plt.ylabel('SNR (Сигнал / Шум)', fontsize=11)
plt.xticks(unique_contrasts)  # Явные засечки для каждого контраста
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(title='Наборы электродов', loc='upper left')

plt.tight_layout()
plt.show()

# =========================================================================
# 4. АЛЬТЕРНАТИВА: ГРУППОВАЯ СТОЛБЧАТАЯ ДИАГРАММА SNR (Grouped Barplot)
# =========================================================================
plt.figure(figsize=(10, 5.5))

ax = sns.barplot(
    data=df_results,
    x='Contrast',
    y='SNR',
    hue='Model',
    palette='tab10'
)

# Подписи значений над столбцами
for p in ax.patches:
    height = p.get_height()
    if not np.isnan(height) and height > 0:
        ax.annotate(
            f'{height:.1f}',
            (p.get_x() + p.get_width() / 2., height),
            ha='center', va='bottom',
            fontsize=8, fontweight='bold',
            xytext=(0, 2),
            textcoords='offset points'
        )

plt.title('Сравнение SNR для каждого контраста и набора электродов для испытуемого 1 от 31.07.2026', fontsize=13, fontweight='bold')
plt.xlabel('Контраст ($\Delta E$)', fontsize=11)
plt.ylabel('SNR', fontsize=11)
plt.ylim(0, df_results['SNR'].max() * 1.15)
plt.legend(title='Модели', bbox_to_anchor=(1.02, 1), loc='upper left')

plt.tight_layout()
plt.show()