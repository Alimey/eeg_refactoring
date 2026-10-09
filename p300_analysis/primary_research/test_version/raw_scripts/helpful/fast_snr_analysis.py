import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ========================================================
# 1. Загрузка обученной модели и данных из сохраненного npz
# ========================================================
model_path = 'trca_trained_model_data/general_models/trca_trained_model_2.npz'
data = np.load(model_path)

W = data['W']
vchans = data['vchans']         # Проекции виртуального канала (n_epochs, n_times)
dE_array = data['dE_array']     # Массив контрастов для каждой эпохи
times_ms = data['times_ms']     # Временная ось в миллисекундах

# ========================================================
# 2. Настройка окон для расчета SNR (в мс)
# ========================================================
# Базовый интервал до стимула — используется как оценка шума
baseline_mask = (times_ms >= -200) & (times_ms <= 0)

left_border = 350
right_border = 550
# Интервал вызванного отклика — окно, где ожидается ВП / P300 (left_border–300 мс)
signal_mask = (times_ms >= left_border) & (times_ms <= right_border)

# ========================================================
# 3. Группировка по dE, расчет линейного SNR и построение ВП
# ========================================================
unique_dE = sorted(np.unique(dE_array[~np.isnan(dE_array)]))

snr_results = {}

plt.figure(figsize=(12, 6))

for de in unique_dE:
    if de == 0:
        continue  # Пропускаем фоновый уровень контраста
        
    mask = (dE_array == de)
    if not np.any(mask):
        continue
    
    # Вычисляем усредненный вызванный потенциал (ВП) для текущего dE (в мкВ)
    evoked_de = vchans[mask].mean(axis=0) * 1e6
    
    # ----------------------------------------------------
    # Расчет SNR как простого отношения мощностей
    # P_signal — средняя мощность отклика в целевом окне
    # P_noise  — средняя мощность сигнала в базовом интервале
    # ----------------------------------------------------
    p_signal = np.mean(evoked_de[signal_mask] ** 2)
    p_noise = np.mean(evoked_de[baseline_mask] ** 2)
    
    if p_noise > 0:
        snr = p_signal / p_noise
    else:
        snr = np.nan
        
    snr_results[de] = snr
    
    # Отображаем ВП с величиной SNR в легенде
    plt.plot(times_ms, evoked_de, label=f'dE = {de} | SNR = {snr:.2f}', linewidth=2)

# Визуальное выделение окон расчета
plt.axvspan(-200, 0, color='gray', alpha=0.15, label='Окно шума (Baseline)')
plt.axvspan(left_border, right_border, color='yellow', alpha=0.15, label='Окно сигнала (left_border–right_border мс)')
plt.axvline(0, color='k', linestyle='--', alpha=0.7, label='Смена стимула (0 мс)')

plt.xlabel('Время (мс)')
plt.ylabel('Амплитуда TRCA (мкВ)')
plt.title('Вызванные потенциалы (ВП) для разных контрастов (TRCA)')
plt.legend(loc='upper right')
plt.grid(True)
plt.tight_layout()
plt.show()

# ========================================================
# 4. Вывод текстового отчета по SNR
# ========================================================
print("=" * 45)
print(f"{'Контраст (dE)':^20} | {'SNR (отношение)':^20}")
print("=" * 45)
for de, snr in snr_results.items():
    print(f"{de:^20.2f} | {snr:^20.2f}")
print("=" * 45)

# ========================================================
# 5. График зависимости SNR от контраста (dE)
# ========================================================
des = list(snr_results.keys())
snrs = list(snr_results.values())

plt.figure(figsize=(8, 5))
plt.plot(des, snrs, marker='o', color='crimson', linewidth=2, markersize=8, label='TRCA SNR')

plt.xlabel('Контраст (dE)')
plt.ylabel('SNR (отношение мощностей)')
plt.title('Зависимость отношения сигнал/шум (SNR) от контраста стимула')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()