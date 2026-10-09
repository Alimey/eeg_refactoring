# -*- coding: utf-8 -*-
"""
Created on Thu Mar 12 19:17:59 2026

@author: Fedosov
"""


import mne
import matplotlib.pyplot as plt
import numpy as np



plt.close('all')
#%%

raw = mne.io.read_raw_bdf('NeoRec_2026-03-12_18-24-38.bdf',preload = True)


raw.filter(2.0,40.0)

raw.notch_filter([50.0,100.0,150.0,200.0])

#raw.plot_psd(tmin= 100,tmax = 2800,fmin = 2,fmax = 40)







#data = raw.get_data()[:,100*250:2800*250]




#fft = np.abs(np.fft.fft(data,axis= 1))

#plt.figure()
#plt.plot(fft.T)




#%%
import pickle


with open('new_seq.pickle','rb') as f:
    seq = pickle.load(f)



print(seq.keys())





int_seq = seq['threshold_steps'][::451]


#%%




events = mne.events_from_annotations(raw)


epochs = mne.Epochs(raw, events[0], event_id = 1, baseline = None, tmin = 0, tmax = 30)





#%%



idx_epoch_max = np.argmax(int_seq)


npochs = epochs.get_data()


max_epoch = npochs[idx_epoch_max]



#%%


#%%
from sklearn.cross_decomposition import CCA
from scipy.signal import welch

sfreq = raw.info['sfreq']
times = np.arange(max_epoch.shape[1]) / sfreq

## Задаем каналы

all_channels = raw.info['ch_names']

# Создаем словарь (название зоны мозга -> список каналов)
brain_regions = {
    'Frontal': [],    # Лобная доля (F, AF, Fp)
    'Central': [],    # Центральная зона (C, FC)
    'Parietal': [],   # Теменная доля (P, CP)
    'Temporal': [],   # Височная доля (T, FT, TP)
    'Occipital': [],  # Затылочная доля (O, PO)
    'Other': []       # Остальные (референсы, ушные электроды, триггеры)
}

# Распределяем каналы по словарю на основе их первых букв
for ch in all_channels:
    ch_upper = ch.upper()
    
    if ch_upper.startswith(('O', 'PO')):
        brain_regions['Occipital'].append(ch)
    elif ch_upper.startswith(('F', 'AF', 'FP')):
        brain_regions['Frontal'].append(ch)
    elif ch_upper.startswith(('C', 'FC')):
        brain_regions['Central'].append(ch)
    elif ch_upper.startswith(('P', 'CP')):
        brain_regions['Parietal'].append(ch)
    elif ch_upper.startswith(('T', 'FT', 'TP')):
        brain_regions['Temporal'].append(ch)
    else:
        brain_regions['Other'].append(ch)

## Минимальный цикл для сравнения All Channels и Occipital на одном графике

configs = {
    'All Channels': all_channels,
    'Selected': brain_regions['Occipital'] + brain_regions['Parietal']
}

colors = {'All Channels': 'gray', 'Selected': 'red'}
offsets = {'All Channels': 0.0, 'Selected': 0.015}  # небольшое смещение по X, чтобы "усы" не накладывались

plt.figure(figsize=(10, 6))
plt.title("VEP vs color step: All Channels vs Selected")

for label, selected_channels in configs.items():
    # 1. Выбираем каналы
    picks_eeg = mne.pick_channels(raw.info['ch_names'], include=selected_channels)
    X = max_epoch[picks_eeg, :].T

    # 2. Подбор лучшей частоты
    freqs = np.arange(7.0, 8.0 + 1e-9, 0.05)
    nperseg = int(sfreq * 20)
    cca_corrs = []

    for f0 in freqs:
        Y = np.c_[
            np.sin(2 * np.pi * f0 * times),
            np.cos(2 * np.pi * f0 * times),
            np.sin(2 * np.pi * 2.0 * f0 * times),
            np.cos(2 * np.pi * 2.0 * f0 * times),
            np.sin(2 * np.pi * 3.0 * f0 * times),
            np.cos(2 * np.pi * 3.0 * f0 * times),
        ]
        cca = CCA(n_components=1)
        cca.fit(X, Y)
        X_c, Y_c = cca.transform(X, Y)
        corr = np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]
        cca_corrs.append(corr)

    best_f0 = freqs[np.argmax(cca_corrs)]

    # 3. Расчет мощности по эпохам
    pow_seq = []
    Y = np.c_[
        np.sin(2 * np.pi * best_f0 * times),
        np.cos(2 * np.pi * best_f0 * times),
        np.sin(2 * np.pi * 2.0 * best_f0 * times),
        np.cos(2 * np.pi * 2.0 * best_f0 * times),
        np.sin(2 * np.pi * 3.0 * best_f0 * times),
        np.cos(2 * np.pi * 3.0 * best_f0 * times),
    ]
    cca = CCA(n_components=1)
    cca.fit(X, Y)

    for epo in npochs:
        epo_selected = epo[picks_eeg, :]
        vchan = epo_selected.T @ cca.x_weights_[:, 0]
        vchan = vchan - np.mean(vchan)

        f_welch, pxx = welch(vchan, fs=sfreq, nperseg=nperseg)
        f_of_interest = np.argmin(np.abs(f_welch - best_f0))
        pow_seq.append(np.mean(pxx[f_of_interest:-1:f_of_interest+2]))

    # 4. Усреднение и расчет стандартного отклонения (дисперсии)
    trans_seq = np.array(int_seq, dtype='float')
    trans_seq[trans_seq > -0.5] = np.log10(trans_seq[trans_seq > -0.5] + 1)

    x_seq, y_seq, std_seq = [], [], []
    for x in np.unique(trans_seq):
        y_vals = np.array(pow_seq)[np.where(trans_seq == x)[0]]
        x_seq.append(x)
        y_seq.append(np.mean(y_vals))
        std_seq.append(np.std(y_vals))

    # 5. Отрисовка на общем графике
    x_shifted = np.array(x_seq) + offsets[label]
    plt.errorbar(x_shifted, y_seq, yerr=std_seq, fmt='-o', capsize=5,
                 color=colors[label], label=label, ecolor=colors[label])

plt.xlabel("Log(Color Step)")
plt.ylabel("VEP Power")
plt.legend()
plt.grid(True)
plt.show()