import numpy as np


def fit_clock(eeg_t, pc_t):
    eeg_t = np.asarray(eeg_t, dtype=float)
    pc_t = np.asarray(pc_t, dtype=float)

    x = eeg_t - eeg_t[0]
    y = pc_t - pc_t[0]

    slope, local_intercept = np.polyfit(x, y, 1)
    predicted = pc_t[0] + slope * x + local_intercept

    return predicted
