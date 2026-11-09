"""Автоматический поиск морганий по лобным каналам и пометка эпох."""

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import skew

from blink_detection import settings as cfg
from blink_detection.channels import frontal_channels


def frontal_signal(raw, wanted=cfg.FRONTAL_CHANNELS):
    """Среднее лобных каналов в мкВ; читаются только эти каналы."""
    names = frontal_channels(raw.ch_names, wanted)
    data = raw.get_data(picks=names) * 1e6
    return data.mean(axis=0), names


def detect_blinks(signal_uv, sfreq, band=cfg.BLINK_BAND_HZ, polarity=cfg.BLINK_POLARITY,
                  robust_z=cfg.BLINK_ROBUST_Z, min_uv=cfg.BLINK_MIN_UV,
                  width_ms=cfg.BLINK_WIDTH_MS, min_interval_ms=cfg.BLINK_MIN_INTERVAL_MS):
    """
    Пики морганий на отфильтрованном лобном сигнале.

    Возвращает индексы пиков, их амплитуды и ширину, порог, знак и
    отфильтрованный сигнал (в ориентации исходного сигнала).
    """
    filtered = mne.filter.filter_data(np.asarray(signal_uv, float), sfreq, band[0], band[1], verbose=False)
    if polarity == "auto":
        polarity = 1.0 if skew(filtered) >= 0 else -1.0
    oriented = filtered * polarity
    median = float(np.median(oriented))
    spread = 1.4826 * float(np.median(np.abs(oriented - median)))
    threshold = max(min_uv, median + robust_z * spread)
    to_samples = sfreq / 1000.0
    peaks, props = find_peaks(oriented, height=threshold,
                              distance=max(1, int(min_interval_ms * to_samples)),
                              width=(width_ms[0] * to_samples, width_ms[1] * to_samples),
                              rel_height=0.5)
    return dict(samples=peaks, amplitudes_uv=oriented[peaks] - median,
                widths_ms=props["widths"] / to_samples, threshold_uv=threshold - median,
                polarity=polarity, filtered=filtered)


def flag_epochs(onsets_ms, blink_ms, filtered, sfreq, first_samp=0,
                epoch_window=cfg.EPOCH_WINDOW_MS, analysis_window=cfg.ANALYSIS_WINDOW_MS,
                half_duration=cfg.BLINK_HALF_DURATION_MS, ptp_threshold=cfg.PTP_THRESHOLD_UV):
    """
    Флаги эпох по двум критериям.

    onsets_ms и blink_ms — в одной шкале (мс от начала отсчётов BDF).
    Моргание задевает окно, если [пик ± half_duration] пересекает его.
    Размах считается по отфильтрованному лобному сигналу во всей эпохе.
    """
    blink_ms = np.sort(np.asarray(blink_ms, float))
    rows = []
    for onset in np.asarray(onsets_ms, float):
        row = {}
        for name, window in (("epoch", epoch_window), ("analysis", analysis_window)):
            low, high = onset + window[0] - half_duration, onset + window[1] + half_duration
            hits = blink_ms[(blink_ms >= low) & (blink_ms <= high)]
            row[f"blinks_in_{name}"] = len(hits)
        start = int(round((onset + epoch_window[0]) * sfreq / 1000)) - first_samp
        stop = int(round((onset + epoch_window[1]) * sfreq / 1000)) - first_samp
        segment = filtered[max(start, 0):max(stop, 0)]
        row["frontal_ptp_uv"] = float(np.ptp(segment)) if len(segment) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table["blink_epoch"] = table.blinks_in_epoch > 0
    table["blink_analysis_window"] = table.blinks_in_analysis > 0
    table["ptp_over_threshold"] = table.frontal_ptp_uv > ptp_threshold
    return table
