import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Загрузка данных
data = np.load('trca_trained_model_data/channels_deletion/2026_07_31_1/trca_model_channels_1.npz')
times_ms = data["times_ms"]
dE_array = data['dE_array']
vchans = data['vchans']

# Окна времени
signal_window = (times_ms >= 50) & (times_ms <= 400)  # Пик VEP
noise_window = (times_ms >= -200) & (times_ms <= 0)     # Предстимульный шум

# Выбираем контраст (например, dE = 12)
target_dE = 9.0
print(len(vchans))
epochs_de = vchans[dE_array == target_dE]
total_epochs = len(epochs_de)

# 2. НАСТРОЙКА ШАГА (Просто и понятно)
step = 3  # Меняйте эту цифру на любой удобный шаг (1, 2, 5, 10 и т.д.)
N_values = np.arange(1, total_epochs + 1, step)

# Добавляем самую последнюю эпоху, если шаг «проскочил» её
if N_values[-1] != total_epochs:
    N_values = np.append(N_values, total_epochs)

results_snr = []
num_repeats = 500  # Сколько раз перемешивать выборку для гладкости

# 3. Расчет SNR для каждого N
for N in N_values:
    snr_list = []
    
    for _ in range(num_repeats):
        # Случайный выбор N эпох
        indices = np.random.choice(total_epochs, size=N, replace=False)
        evoked = epochs_de[indices].mean(axis=0)
        
        # Сигнал и Шум
        signal_amp = np.max(evoked[signal_window])
        noise_std = np.std(evoked[noise_window])
        
        # Считаем отношение Сигнал/Шум
        snr = signal_amp / (noise_std + 1e-8)
        snr_list.append(snr)
    
    results_snr.append({
        'N_averages': N,
        'SNR': np.mean(snr_list)
    })

df_snr = pd.DataFrame(results_snr)

# 4. Построение графика
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))

plt.plot(df_snr['N_averages'], df_snr['SNR'], 'o-', color='crimson', linewidth=2)

plt.title(f'Зависимость SNR от числа усреднений (dE = {target_dE}, шаг = {step})', fontsize=12, fontweight='bold')
plt.xlabel('Число усредненных эпох (N)', fontsize=11)
plt.ylabel('SNR (Сигнал / Шум)', fontsize=11)
plt.grid(True)
plt.show()
