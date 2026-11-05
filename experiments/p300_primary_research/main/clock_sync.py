"""PC-clock <-> EEG-clock alignment."""

import numpy as np

from config import USE_AFFINE_CLOCK_FIT


def fit_clock(eeg_t, pc_t):
    """
    Map EEG time to computer time.

    Returns
    -------
    predicted_pc_t, residual_s, slope, intercept
    """
    eeg_t = np.asarray(eeg_t, dtype=float)
    pc_t = np.asarray(pc_t, dtype=float)

    if USE_AFFINE_CLOCK_FIT:
        x = eeg_t - eeg_t[0]
        y = pc_t - pc_t[0]

        slope, local_intercept = np.polyfit(x, y, 1)
        predicted = pc_t[0] + slope * x + local_intercept

        intercept = (
            pc_t[0]
            + local_intercept
            - slope * eeg_t[0]
        )
    else:
        slope = 1.0
        intercept = float(np.median(pc_t - eeg_t))
        predicted = eeg_t + intercept

    residual = pc_t - predicted
    return predicted, residual, float(slope), float(intercept)
