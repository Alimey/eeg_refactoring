from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import matplotlib.pyplot as plt
import mne
from sklearn.cross_decomposition import CCA
from scipy.signal import welch
import pickle


####### Старая часть кода

raw = mne.io.read_raw_bdf('NeoRec_2026-03-12_18-24-38.bdf',preload = True)
raw.filter(2.0,40.0)
raw.notch_filter([50.0,100.0,150.0,200.0])

with open('new_seq.pickle','rb') as f:
    seq = pickle.load(f)
int_seq = seq['threshold_steps'][::451]

events = mne.events_from_annotations(raw)
epochs = mne.Epochs(raw, events[0], event_id = 1, baseline = None, tmin = 0, tmax = 30)

idx_epoch_max = np.argmax(int_seq)
npochs = epochs.get_data()
max_epoch = npochs[idx_epoch_max]

sfreq = raw.info['sfreq']
times = np.arange(max_epoch.shape[1]) / sfreq

picks_eeg_base = mne.pick_types(raw.info, eeg=True, exclude='bads')

wind_size = int(2.0 * sfreq)
f0 = 7.5

Y = np.c_[
    np.sin(2 * np.pi * f0 * times),
    np.cos(2 * np.pi * f0 * times),
    np.sin(2 * np.pi * 2.0*f0 * times),
    np.cos(2 * np.pi * 2.0*f0 * times),
    np.sin(2 * np.pi * 3.0*f0 * times),
    np.cos(2 * np.pi * 3.0*f0 * times),
]

def form_vchan(picks_eeg):
    n_epochs = 10
    vchan_lst = []

    for idx_epoch in range(n_epochs):
        cca = CCA(n_components=1)
        X = npochs[idx_epoch][picks_eeg, :].T
        cca.fit(X, Y)

        loc_vchan = X @ cca.x_weights_[:, 0]
        loc_vchan = loc_vchan - np.mean(loc_vchan)

        vchan_lst.append(loc_vchan)

    vchan = np.concatenate(vchan_lst)

    return vchan

def vchan_cutting(vchan):
    """ Функция для нарезки массива на окошки """

    windows = sliding_window_view(vchan, window_shape=wind_size)
    return windows[::wind_size]

######## Удаление каналов

# 1. Функция определения зоны мозга по названию
def get_zone_key(ch_name):
    ch_name = ch_name.upper()
    if ch_name.startswith('FP'): return 'Frontal Pole'
    elif ch_name.startswith('F'): return 'Frontal'
    elif ch_name.startswith('C'): return 'Central'
    elif ch_name.startswith('P'): return 'Parietal'
    elif ch_name.startswith('O'): return 'Occipital'
    elif ch_name.startswith('T'): return 'Temporal'
    else: return 'Other'

# 2. Группируем номера каналов в словарь по зонам
zones_dict = {}

for idx in picks_eeg_base:
    ch_name = raw.info['ch_names'][idx]
    zone = get_zone_key(ch_name)

    if zone not in zones_dict:
        zones_dict[zone] = []
    
    zones_dict[zone].append(int(idx))

print(zones_dict)

# 3. Удаляем зоны последовательно и считаем SNR

SNR_zones = []

for _, zone_arr in zones_dict.items():
    picks_eeg = picks_eeg_base[~np.isin(picks_eeg_base, zone_arr)]

    vchan = form_vchan(picks_eeg)
    n_total_windows = len(vchan) // wind_size

    # режем окошки
    windows = vchan_cutting(vchan)

    avg_window = np.mean(windows, axis=0)

    # считаем спектр мощности
    frequencies, power_spectrum = welch(
        avg_window, 
        fs=sfreq,
        nperseg=wind_size
    )
    # power_spectrum[номер окна][номер частоты] = мощность
    
    # находим мощность ближайшей к f0 гармоники
    idx_nearest = np.argmin(np.abs(frequencies - f0))
    P_signal = power_spectrum[idx_nearest]

    # находим мощность шума
    exclusion_zone = 0.5
    noise_mask = ((frequencies <= (f0 - exclusion_zone)) & (frequencies >= 3.0)) \
                    | ((frequencies >= (f0 + exclusion_zone)) & (frequencies <= 9.0))
    P_noise = np.mean(power_spectrum[noise_mask])

    SNR_zones.append(P_signal / P_noise)

# 4. График

group_names = list(zones_dict.keys()) # или задай вручную: ['Frontal', 'Central', 'Parietal', ...]

plt.figure(figsize=(10, 5)) # можно чуть расширить график, чтобы длинные названия влезли

# 1. Сначала строим сам график по индексам 0, 1, 2...
plt.plot(np.arange(len(SNR_zones)), SNR_zones, 'o-', linewidth=2, markersize=6)

# 2. ПОДМЕНЯЕМ цифры на текстовые названия
plt.xticks(
    ticks=np.arange(len(SNR_zones)), # где ставить отметки (на местах 0, 1, 2...)
    labels=group_names,              # какой текст на них написать
    rotation=45                      # (опционально) повернуть текст на 45 градусов, если названия длинные
)

plt.ylabel("SNR")
plt.xlabel("Исключаемые группы")
plt.grid(True, linestyle='--', alpha=0.5) # добавляет аккуратную сетку
plt.tight_layout() # автоматически подгоняет отступы, чтобы подписи не обрезались
plt.show()
