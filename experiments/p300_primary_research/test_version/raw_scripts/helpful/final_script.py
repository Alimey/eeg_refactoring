# -*- coding: utf-8 -*-
"""
Created on Fri Oct 10 18:42:49 2025
Adapted by ChatGPT for ERP pipeline:
 - drop bad start/end events
 - create 'deviant' events when inter-event interval ~2s (insert 1s event)
 - rename original events -> 'standard'
 - apply notch and bandpass filters
 - epoch, compute evokeds, plot comparison
 - set montage (10-10 / standard_1020) with optional channel renaming helper
 - cluster permutation test between conditions
@author: Fedosov + ChatGPT
"""
# ----------------------------
# TRCA implementation for ERP
# ----------------------------
import numpy as np
import matplotlib.pyplot as plt
import mne

def trca_fit(epochs_data):
    """
    Fit TRCA spatial filters.
    Input:
      epochs_data: ndarray, shape (n_trials, n_channels, n_times)
    Returns:
      W: ndarray (n_channels, n_components) spatial filters (columns are filters)
      eigenvals: ndarray (n_components,) eigenvalues sorted descending
      S, Q: matrices used in TRCA (for reference)
    Notes:
      - We compute S = sum_{i != j} X_i X_j^T (inter-trial covariance)
      - Q = sum_k X_k X_k^T (sum of within-trial covariance)
      - Solve generalized eigenproblem S w = lambda Q w by computing pinv(Q) @ S
    """
    X = epochs_data  # alias
    n_trials, n_chan, n_times = X.shape

    # Center each trial in time (remove temporal mean per channel/trial)
    Xc = X - X.mean(axis=2, keepdims=True)

    # Compute S = sum_{i != j} X_i X_j^T
    S = np.zeros((n_chan, n_chan))
    for i in range(n_trials):
        Xi = Xc[i]
        for j in range(i + 1, n_trials):
            Xj = Xc[j]
            S += Xi @ Xj.T + Xj @ Xi.T  # add both symmetric parts

    # Compute Q = sum_k X_k X_k^T
    Q = np.zeros((n_chan, n_chan))
    for k in range(n_trials):
        Xk = Xc[k]
        Q += Xk @ Xk.T

    # Regularize Q slightly to avoid singularity
    reg = 1e-6 * np.trace(Q) / n_chan
    Q_reg = Q + reg * np.eye(n_chan)

    # Solve generalized eigenproblem by eigen-decomposition of pinv(Q) @ S
    # This gives columns of W as eigenvectors
    try:
        # prefer np.linalg.eig (general approach)
        M = np.linalg.pinv(Q_reg) @ S
        eigenvals, eigenvecs = np.linalg.eig(M)
    except np.linalg.LinAlgError:
        raise RuntimeError("Eigen decomposition failed. Check input data / regularization.")

    # Sort eigenvectors by descending eigenvalue (real parts)
    idx = np.argsort(np.real(eigenvals))[::-1]
    eigenvals = np.real(eigenvals[idx])
    eigenvecs = np.real(eigenvecs[:, idx])

    W = eigenvecs  # columns are spatial filters
    return W, eigenvals, S, Q_reg


def trca_patterns(epochs_data, W):
    """
    Estimate forward patterns for each TRCA component (sensor space maps).
    Using the regression formula: a = sum_k X_k y_k^T / sum_k y_k y_k^T,
    where y_k = w^T X_k is component time series for trial k.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components) spatial filters
    Returns:
      patterns: (n_chan, n_components) forward patterns (maps)
    """
    X = epochs_data
    n_trials, n_chan, n_times = X.shape
    n_components = W.shape[1]
    patterns = np.zeros((n_chan, n_components))

    for c in range(n_components):
        w = W[:, c:c+1]  # (n_chan, 1)
        num = np.zeros((n_chan, 1))
        den = 0.0
        for k in range(n_trials):
            Xk = X[k]  # (n_chan, n_times)
            yk = (w.T @ Xk)[0]  # (n_times,)
            num += (Xk @ yk[:, None])  # (n_chan, 1) accumulate Xk * yk
            den += (yk @ yk)  # scalar
        if den == 0:
            patterns[:, c] = 0.0
        else:
            a = (num / den).ravel()
            patterns[:, c] = a
    return patterns


def trca_project_trials(epochs_data, W):
    """
    Project raw trials using TRCA filters.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components)
    Returns:
      proj: (n_components, n_trials, n_times) projected time series
    """
    X = epochs_data
    n_trials = X.shape[0]
    n_components = W.shape[1]
    n_times = X.shape[2]
    proj = np.zeros((n_components, n_trials, n_times))
    for k in range(n_trials):
        proj[:, k, :] = W.T @ X[k]
    return proj






import numpy as np
import mne
import matplotlib.pyplot as plt
from mne.stats import permutation_cluster_test

plt.close('all')

#####################
# User parameters
#####################

BDF_PATH = 'C:\\Users\\Fedosov\\Documents\\projects\\colorimetry\\IPPI\\NeoRec_2025-11-07_16-38-51.bdf'
EXPECTED_EVENTS = 777            # expected number after trimming
IGNORE_FIRST_N = 0        # how many events at start to ignore (set >=0)
IGNORE_LAST_N = 0              # how many events at end to ignore (set >=0)




time_points_raw = [[13,51,13.708819],
[14,3,14.209558],
[14,18,34.394104],
[14,28,33.95002],
[14,39,12.528842],
[14,50,35.558115],
[15,6,25.643071]]


time_points_sec = [a[0]*60*60+a[1]*60+a[2] for a in time_points_raw]



time_points_PC = [time_points_sec[i] -time_points_sec[0] for i in range(len(time_points_sec))]







# Filtering parameters
NOTCH_FREQS = [50, 100, 150, 200]   # mains/harmonics to notch
BANDPASS = (1.0, 40.0)              # final bandpass for ERP analysis

# Epoching
TMIN = -0.2       # seconds before event
TMAX = 0.8        # seconds after event
BASELINE = (None, 0)  # baseline correction: (start, end) in sec. None means use tmin.


ALPHA = 0.05


n_direction = 5 #0 ... 6 ##5 # number of direction we explore

# Montage / channel rename helper
MONTAGE_NAME = 'standard_1020'   # 10-10-ish montage available in MNE
# Provide a mapping if your channel labels differ from MNE standard names.
# Example: chan_rename_map = {'EEG 001':'Fp1', 'EEG 002':'Fp2', ...}
chan_rename_map = {
    # Fill with your mapping if needed; otherwise leave empty {}.
    # 'old_name': 'new_MNE_name',
}

#####################
# Load raw file
#####################
print("Loading raw data...")
raw = mne.io.read_raw_bdf(BDF_PATH, preload=True, verbose='info')


eeg_times_raw = mne.events_from_annotations(raw)[0][1:,0]
eeg_times = (eeg_times_raw)/raw.info['sfreq']



print(time_points_PC[-1])
print(eeg_times[-1])


print(eeg_times[0]+time_points_PC)


time_points_PC.append(5500)

final_time_points = eeg_times[0]+time_points_PC





sfreq = raw.info['sfreq']
print(f"Sampling rate: {sfreq} Hz")
print("Original channel names:", raw.ch_names)

# Optional: rename channels to standard names if you provide a mapping
if chan_rename_map:
    print("Renaming channels according to provided mapping...")
    raw.rename_channels(chan_rename_map)
    print("Renamed channels:", raw.ch_names)
    
    

raw_A1A2 = raw.copy().pick_channels(['A1','A2'])
raw = raw.drop_channels(['A1','A2'])

annotations = raw.annotations

info = raw.info

# --- исходные данные ---
data = raw.get_data()
ch_names = raw.ch_names

# --- данные ушей ---
A1 = raw_A1A2.get_data(picks='A1')[0] if 'A1' in raw_A1A2.ch_names else None
A2 = raw_A1A2.get_data(picks='A2')[0] if 'A2' in raw_A1A2.ch_names else None

# --- пере-референсинг каналов по правилам ---
reref_data = np.zeros_like(data)

for i, ch in enumerate(ch_names):
    if 'A1A2' in ch and (A1 is not None and A2 is not None):
        ref = 0.5 * (A1 + A2)
        reref_data[i] = data[i] + ref
    elif 'A1' in ch and (A1 is not None):
        reref_data[i] = data[i] + A1
    elif 'A2' in ch and (A2 is not None):
        reref_data[i] = data[i] + A2
    else:
        reref_data[i] = data[i]  # если канал не содержит ушей в названии 
raw = mne.io.RawArray(reref_data, info)    


raw.set_annotations(annotations)

raw = raw.set_eeg_reference(ref_channels='average')



    
#%%
mapping = {}
for ch in raw.ch_names:
    base = ch.replace('-A1A2', '').replace('-A1', '').replace('-A2', '')

    # Apply capitalization rules:
    if base.startswith('Po'):
        base = base.replace('Po', 'PO', 1)
    elif base.startswith('Cp'):
        base = base.replace('Cp', 'CP', 1)
    elif base.startswith('Fc'):
        base = base.replace('Fc', 'FC', 1)
    elif base.startswith('Ft'):
        base = base.replace('Ft', 'FT', 1)
    elif base.startswith('Tp'):
        base = base.replace('Tp', 'TP', 1)
    # Keep 'Fp' as is (MNE uses Fp1, Fpz, etc.)
    # All other labels (Fz, Cz, Pz, etc.) are already fine.

    mapping[ch] = base

# Apply renaming
raw.rename_channels(mapping)

montage = mne.channels.make_standard_montage(MONTAGE_NAME)
raw.set_montage(montage, on_missing='ignore')  # ignore channels missing from montage
print("Montage applied.")

#%%

# Initial quick cleaning: notch mains and a relaxed high-pass to remove slow drift for plotting
print("Applying initial notch filter (for visualization) and 0.5-70 bandpass for quick inspection...")
raw.notch_filter(NOTCH_FREQS, picks='eeg', verbose='info')
raw.filter(0.5, 70., picks='eeg', fir_design='firwin', verbose='info')

# Show quick plot if you want to inspect (comment out if running headless)
# raw.plot(block=True)

#####################
# Extract events from annotations
#####################
print("Extracting ellllllllllllllllllllllllllllllllllvents from annotations...")
events_from_annot = mne.events_from_annotations(raw)
events = events_from_annot[0]      # Nx3 array: [sample, 0, event_code]
orig_event_id = events_from_annot[1]  # dict mapping label->int

print("Annotation keys found:", orig_event_id)
if len(orig_event_id) == 0:
    raise RuntimeError("No events found in annotations. Check the annotation labels in the BDF.")



N_steps = int((time_points_PC[n_direction+1]-time_points_PC[n_direction])//(120.0*0.8))

for nn in range(N_steps):
    
    
    raw_crop = raw.copy().crop(final_time_points[n_direction],final_time_points[n_direction+1])
    
    # Drop first/last events per user parameters
    if IGNORE_FIRST_N > 0 or IGNORE_LAST_N > 0:
        print(f"Ignoring first {IGNORE_FIRST_N} and last {IGNORE_LAST_N} events (as specified).")
    
    
    events_times,events_id = mne.events_from_annotations(raw_crop)
    
    
    

    events_trimmed = events_times[IGNORE_FIRST_N+120*nn: IGNORE_FIRST_N+120*(nn+1)]#events[IGNORE_FIRST_N+960: IGNORE_FIRST_N+1080]
    
    print(f"Number of events after trimming: {events_trimmed.shape[0]}")

  
    print("Epoching...")
    
    
    
    epochs = mne.Epochs(raw, events_trimmed, event_id=1,
                        tmin=TMIN, tmax=TMAX, baseline=BASELINE,
                        preload=True, picks='eeg', reject_by_annotation=True)
    
    epochs_to_fit = mne.Epochs(raw, events_trimmed, event_id=1,
                        tmin=0.1, tmax=0.5, baseline=None,
                        preload=True, picks='eeg', reject_by_annotation=True)
    
    print("Epochs loaded:")
    print(epochs)
    
  

    
   
    # Get data: (n_trials, n_channels, n_times)
    data_train = epochs_to_fit.get_data()  # units: Volts
    # If desired, optionally re-reference or pick subset of sensors, e.g. only EEG:
    picks = mne.pick_types(epochs.info, eeg=True, meg=False)
    # Keep data channels order matching epochs.info
    data_train = data_train[:, :, :]  # already in channel order epochs.ch_names
    
    # Fit TRCA
    W, eigvals, S, Q = trca_fit(data_train)
    print("TRCA fitted. Eigenvalues (descending):", eigvals[:6])
    
    # Choose how many components to keep:
    n_components_use = 4
    W_use = W[:, :n_components_use]  # (n_chan, n_components)
    patterns = trca_patterns(data_train, W_use)  # (n_chan, n_components)
    
    # Project trials for both standard and deviant (to compare)
    proj_std = trca_project_trials(epochs.get_data(), W_use)  # (n_comp, n_trials, n_times)
    
    # Compute evoked (average across trials) in component space
    evoked_comp_std = proj_std.mean(axis=1)  # (n_comp, n_times)
    
    # Times vector
    times = epochs.times  # seconds
    
    
    
    # TRCA component time series (convert units to µV-equivalent by scaling pattern norm,
    # but component units are in Volts because W^T * X (Volts) => Volts)
    for comp_idx in range(n_components_use):
        comp_std = evoked_comp_std[comp_idx, :] * 1e6
        
        plt.figure(figsize=(9, 5))
        #plt.plot(times * 1000, sensor_std, label=f'Sensor {chan} (standard)', linestyle='--')
        #plt.plot(times * 1000, sensor_dev, label=f'Sensor {chan} (deviant)', linestyle=':')
        plt.plot(times * 1000, comp_std, label=f'TRCA comp{comp_idx+1} (standard)', linewidth=2)
        
        plt.axvline(0, color='k', linestyle='--', linewidth=1)
        plt.xlabel('Time (ms)')
        plt.ylabel('Amplitude (µV)')
        plt.title(f'TRCA component {comp_idx+1}, step {nn}')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
    # Plot topomap for TRCA component pattern(s)
    # We need an info object; use epochs.info (channels must match)
    info = epochs.info.copy()
    
    # If you want to scale patterns for plotting (recommended), normalize each pattern by its max abs
    patterns_plot = patterns.copy()
    for c in range(patterns_plot.shape[1]):
        mx = np.max(np.abs(patterns_plot[:, c]))
        if mx != 0:
            patterns_plot[:, c] = patterns_plot[:, c] / mx
    
    # Plot first few component topographies
    for c in range(n_components_use):
        v_max_abs = np.max(np.abs(patterns_plot[:,c]))
        fig = mne.viz.plot_topomap(patterns_plot[:, c], info, show=True, names=info.ch_names, outlines='head', sphere=(0., 0.02, 0., 0.09), contours=0,vlim = (-v_max_abs, v_max_abs))
        #plt.title(f'TRCA pattern component {c+1}')
        #plt.show()
    



#%%












'''


# Also plot the difference wave
evoked_diff = mne.combine_evoked([evoked_deviant, evoked_standard], weights=[1, -1])
evoked_diff.plot(spatial_colors=True, time_unit='s', show=True)

#####################
# Topographies: map at peak latencies
#####################
print("Computing topographies at peaks...")
# Find peak times for each evoked (absolute)
peak_std = evoked_standard.get_peak(ch_type='eeg', time_as_index=False)[1]
peak_dev = evoked_deviant.get_peak(ch_type='eeg', time_as_index=False)[1]
print(f"Standard peak time (s): {peak_std:.3f}, Deviant peak time (s): {peak_dev:.3f}")

# Plot topomap around peak times
evoked_standard.plot_topomap(times=[peak_std], ch_type='eeg', time_unit='s', title='Standard peak topomap')
evoked_deviant.plot_topomap(times=[peak_dev], ch_type='eeg', time_unit='s', title='Deviant peak topomap')

#####################
# Cluster permutation test (sensor × time)
#####################
print("Preparing data for cluster permutation test...")

# Get data arrays: shape (n_trials, n_channels, n_times)
data_std = epochs['standard'].get_data()
data_dev = epochs['deviant'].get_data()

n_std, n_chan, n_times = data_std.shape
n_dev = data_dev.shape[0]

print(f"Data shapes - standard: {data_std.shape}, deviant: {data_dev.shape}")

# For permutation_cluster_test we need either:
# - list of arrays [X_std_alltrials, X_dev_alltrials] where each has shape (n_samples, n_features)
# We'll reshape channels x times to features.
X_std = data_std.reshape(n_std, n_chan * n_times)
X_dev = data_dev.reshape(n_dev, n_chan * n_times)

# Optionally: balance trial counts by random subsampling to the smaller N (paired tests require equal N)
if n_std != n_dev:
    print("Unequal trial counts detected. Subsampling the larger condition to match the smaller for the permutation test.")
    if n_std > n_dev:
        rng = np.random.RandomState(42)
        sel = rng.choice(n_std, size=n_dev, replace=False)
        X_std = X_std[sel]
        n_samples = n_dev
    else:
        rng = np.random.RandomState(42)
        sel = rng.choice(n_dev, size=n_std, replace=False)
        X_dev = X_dev[sel]
        n_samples = n_std
else:
    n_samples = n_std

print(f"Samples per condition used for test: {n_samples}")

# Run permutation cluster test
print("Running permutation cluster test (this may take a while for many permutations)...")
threshold = None  # uses default t-threshold from t-distribution
T_obs, clusters, cluster_p_values, H0 = permutation_cluster_test([X_std, X_dev],
                                                                 n_permutations=N_PERMUTATIONS,
                                                                 tail=0,
                                                                 n_jobs=1,
                                                                 threshold=threshold,
                                                                 out_type='mask',
                                                                 verbose=True)

# T_obs is shape (n_features,) - reshape back to (n_chan, n_times)
T_obs = T_obs.reshape(n_chan, n_times)

# identify significant clusters
significant_cluster_idxs = np.where(cluster_p_values < ALPHA)[0]
print("Cluster p-values:", cluster_p_values)
if len(significant_cluster_idxs) == 0:
    print("No significant clusters found at alpha =", ALPHA)
else:
    print(f"Significant cluster indices (p < {ALPHA}):", significant_cluster_idxs)
    # For visualization, convert masks back to channel x time
    for idx in significant_cluster_idxs:
        mask = clusters[idx]  # mask is shape (n_features,) because out_type='mask'
        mask2d = mask.reshape(n_chan, n_times)
        # compute mean T inside cluster and cluster p-value
        pval = cluster_p_values[idx]
        print(f"Cluster {idx} p-value: {pval:.4f}")
        # find time indices that are in the cluster
        cluster_time_mask = mask2d.any(axis=0)
        times = epochs.times[cluster_time_mask]
        print(f"Cluster spans time(s) (s): {times[0]:.3f} to {times[-1]:.3f}")
        # Plot topomap of cluster-averaged difference at cluster center time
        # compute difference evoked across conditions:
        # we use mean across trials for each condition, then difference
        mean_std = data_std.mean(axis=0) if data_std.shape[0] > 0 else np.zeros((n_chan, n_times))
        mean_dev = data_dev.mean(axis=0) if data_dev.shape[0] > 0 else np.zeros((n_chan, n_times))
        diff = mean_dev - mean_std
        # pick time index in middle of cluster times
        mid_time_idx = np.where(cluster_time_mask)[0][len(np.where(cluster_time_mask)[0]) // 2]
        mid_time = epochs.times[mid_time_idx]
        print(f"Plotting topomap for cluster {idx} at time {mid_time:.3f}s")
        mne.viz.plot_topomap(diff[:, mid_time_idx], evoked_standard.info, show=True, names=None,
                             show_names=False, title=f'Cluster {idx} diff at {mid_time:.3f}s')

print("Cluster test complete.")

#####################
# Save outputs optionally
#####################
# You can save evoked objects or epochs for later:
# evoked_standard.save('evoked_standard-ave.fif')
# evoked_deviant.save('evoked_deviant-ave.fif')
# epochs.save('epochs-epo.fif', overwrite=True)

print("Script finished. Inspect the figures and cluster results. Tweak parameters if needed.")
'''