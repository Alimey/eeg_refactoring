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




plt.figure()
plt.plot(seq['threshold_steps'])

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

# берём только EEG-каналы
picks_eeg = mne.pick_types(raw.info, eeg=True, exclude='bads')
X = max_epoch[picks_eeg, :].T   # shape: (n_times, n_channels)

# на всякий случай уберём среднее
#X = X - X.mean(axis=0, keepdims=True)

freqs = np.arange(7.0, 8.0 + 1e-9, 0.05)
nperseg = int(sfreq * 20)

cca_corrs = []
virtual_channels = []
psd_list = []
f_welch = None

plt.figure(figsize=(10, 6))

for f0 in freqs:
    Y = np.c_[
        np.sin(2 * np.pi * f0 * times),
        np.cos(2 * np.pi * f0 * times),
        np.sin(2 * np.pi * 2.0*f0 * times),
        np.cos(2 * np.pi * 2.0*f0 * times),
        np.sin(2 * np.pi * 3.0*f0 * times),
        np.cos(2 * np.pi * 3.0*f0 * times),
    ]
    #Y = Y - Y.mean(axis=0, keepdims=True)

    cca = CCA(n_components=1)
    cca.fit(X, Y)

    X_c, Y_c = cca.transform(X, Y)
    corr = np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]
    cca_corrs.append(corr)

    # виртуальный канал как линейная комбинация EEG-каналов
    vchan = X @ cca.x_weights_[:, 0]
    vchan = vchan - np.mean(vchan)
    virtual_channels.append(vchan)

    f_welch, pxx = welch(vchan, fs=sfreq, nperseg=nperseg)
    psd_list.append(pxx)

    plt.plot(f_welch, pxx, label=f'{f0:.1f} Hz')

plt.xlim(2, 20)
plt.xlabel('Frequency, Hz')
plt.ylabel('PSD')
plt.title('PSD of CCA virtual channel for different reference frequencies')
plt.grid(True)
plt.legend(ncol=2)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(freqs, cca_corrs, 'o-')
plt.xlabel('Reference frequency, Hz')
plt.ylabel('Canonical correlation')
plt.title('CCA correlation vs reference frequency')
plt.grid(True)
plt.tight_layout()
plt.show()
best_idx = np.argmax(cca_corrs)
best_f0 = freqs[best_idx]
best_vchan = virtual_channels[best_idx]

print('Best f0:', best_f0)
print('Best canonical corr:', cca_corrs[best_idx])

f_best, pxx_best = welch(best_vchan, fs=sfreq, nperseg=nperseg)

plt.figure(figsize=(8, 4))
plt.plot(f_best, pxx_best)
plt.xlim(2, 20)
plt.xlabel('Frequency, Hz')
plt.ylabel('PSD')
plt.title(f'Best CCA virtual channel PSD, f0={best_f0:.1f} Hz')
plt.grid(True)
plt.tight_layout()

#%%

pow_seq = list()


f0 =best_f0

Y = np.c_[
    np.sin(2 * np.pi * f0 * times),
    np.cos(2 * np.pi * f0 * times),
    np.sin(2 * np.pi * 2.0*f0 * times),
    np.cos(2 * np.pi * 2.0*f0 * times),
    np.sin(2 * np.pi * 3.0*f0 * times),
    np.cos(2 * np.pi * 3.0*f0 * times),
]

cca = CCA(n_components=1)


X = max_epoch[picks_eeg, :].T   # shape: (n_times, n_channels)


cca.fit(X, Y)


FITNEW = False
for epo in npochs:
    
    if FITNEW:
        cca.fit(epo.T, Y)

    X_c, Y_c = cca.transform(epo.T, Y)
    corr = np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]
    
    # виртуальный канал как линейная комбинация EEG-каналов
    vchan = epo.T @ cca.x_weights_[:, 0]
    vchan = vchan - np.mean(vchan)
    
    
    f_welch, pxx = welch(vchan, fs=sfreq, nperseg=nperseg)
    
    f_of_interest = np.argmin(np.abs(f_welch-f0))
    
    pow_seq.append(np.mean(pxx[f_of_interest:-1:f_of_interest+2]))


    
#%%


trans_seq = np.array(int_seq,dtype = 'float')

trans_seq[trans_seq>-0.5] = np.log10(trans_seq[trans_seq>-0.5]+1)



plt.figure()
plt.plot(trans_seq,pow_seq,linestyle = '',marker = 'o')
plt.show()




#%%




x_seq = list()
y_seq = list()

for x in np.unique(trans_seq):
    y_mean = np.mean(np.array(pow_seq)[np.where(trans_seq == x)[0]])
    
    x_seq.append(x)
    y_seq.append(y_mean)
    
    
plt.figure()
plt.title("VEP vs color step")
plt.plot(x_seq,y_seq)
plt.show()


