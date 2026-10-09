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

picks_eeg = mne.pick_types(raw.info, eeg=True, exclude='bads')


####### Продолжение

wind_size = int(sfreq * 2.0)
f0 = 7.5

Y = np.c_[
    np.sin(2 * np.pi * f0 * times),
    np.cos(2 * np.pi * f0 * times),
    np.sin(2 * np.pi * 2.0*f0 * times),
    np.cos(2 * np.pi * 2.0*f0 * times),
    np.sin(2 * np.pi * 3.0*f0 * times),
    np.cos(2 * np.pi * 3.0*f0 * times),
]

###### Делаем vchan из нескольких эпох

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

###### Начало новой части

def vchan_cutting(vchan):
    """ Функция для нарезки массива на окошки """

    windows = sliding_window_view(vchan, window_shape=wind_size)
    return windows[::wind_size]

def my_velch(fs, n_min, n_max, picks_eeg):
    """ Основная функция с циклом по числу окошек """

    vchan = form_vchan(picks_eeg)
    n_total_windows = len(vchan) // wind_size

    n_rand_iters = 100 # сколько случайных выборок для каждого кол-ва окон 

    # режем окошки
    windows = vchan_cutting(vchan)

    # массив готовых SNR для каждого числа окошек
    SNR = []

    # итерация по числу окошек
    for n_windows in range(n_min, n_max):

        # массив SNR для каждой случайной итерации
        SNR_iter = []

        for _ in range(n_rand_iters):
            rand_indices = np.random.choice(n_total_windows, size=n_windows, replace=False)
            rand_windows = windows[rand_indices]

            avg_window = np.mean(rand_windows, axis=0)

            # считаем спектр мощности
            frequencies, power_spectrum = welch(
                avg_window, 
                fs=fs,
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

            # считаем SNR и кладем в массив для усреднения
            SNR_iter.append(P_signal / P_noise)

        # заполняем готовый массив
        SNR.append(np.mean(np.array(SNR_iter)))

    return SNR

snr_by_windows = my_velch(sfreq, 1, 150, picks_eeg)

plt.figure()
plt.plot(range(1, len(snr_by_windows)), snr_by_windows[1:], 'o-')
plt.xlabel('Number of windows (K)')
plt.ylabel('SNR')
plt.title('SNR vs Number of Windows')
plt.grid(True)
plt.show()
