"""Автоматический поиск морганий по лобным каналам и пометка эпох."""

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import skew

from blink_detection import settings as cfg
from blink_detection.channels import frontal_channels


def channel_quality(data_uv, sfreq, band=cfg.BLINK_BAND_HZ):
    """Устойчивый разброс каждого канала в полосе поиска морганий, мкВ (1.4826·MAD)."""
    filtered = mne.filter.filter_data(np.asarray(data_uv, float), sfreq, band[0], band[1], verbose=False)
    median = np.median(filtered, axis=1, keepdims=True)
    return 1.4826 * np.median(np.abs(filtered - median), axis=1)


def frontal_signal(raw, wanted=cfg.FRONTAL_CHANNELS):
    """
    Среднее исправных лобных каналов в мкВ; читаются только лобные каналы.

    Канал исключается, если он плоский (разброс < FLAT_CHANNEL_UV), слишком шумный
    (> NOISY_CHANNEL_UV) или при трёх и более каналах его разброс больше
    NOISY_CHANNEL_RATIO × медианы остальных. Моргания редки и на разброс
    (MAD) почти не влияют, а оторванный или «плавающий» электрод — влияет.
    """
    names = frontal_channels(raw.ch_names, wanted)
    data = raw.get_data(picks=names) * 1e6
    spread = channel_quality(data, raw.info["sfreq"])
    excluded = {}
    for i, name in enumerate(names):
        others = np.delete(spread, i)
        if spread[i] < cfg.FLAT_CHANNEL_UV:
            excluded[name] = f"плоский, разброс {spread[i]:.2f} мкВ"
        elif spread[i] > cfg.NOISY_CHANNEL_UV:
            excluded[name] = f"шумный, разброс {spread[i]:.0f} мкВ"
        elif len(names) >= 3 and spread[i] > cfg.NOISY_CHANNEL_RATIO * np.median(others):
            excluded[name] = f"разброс {spread[i]:.0f} мкВ — в {spread[i] / np.median(others):.1f} раза больше остальных"
    keep = [i for i, name in enumerate(names) if name not in excluded]
    if not keep:
        raise ValueError(f"Все лобные каналы исключены: {excluded}. Задайте FRONTAL_CHANNELS в settings.py.")
    for name, reason in excluded.items():
        print(f"  Канал {name} не используется для поиска морганий: {reason}", flush=True)
    return data[keep].mean(axis=0), [names[i] for i in keep], excluded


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
    polarity = float(polarity)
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
    В blink_ids_* — номера морганий (с 1, в порядке blink_ms), задевших окно.
    """
    blink_ms = np.asarray(blink_ms, float)
    rows = []
    for onset in np.asarray(onsets_ms, float):
        row = {}
        for name, window in (("epoch", epoch_window), ("analysis", analysis_window)):
            low, high = onset + window[0] - half_duration, onset + window[1] + half_duration
            hits = np.flatnonzero((blink_ms >= low) & (blink_ms <= high)) + 1
            row[f"blinks_in_{name}"] = len(hits)
            row[f"blink_ids_{name}"] = ";".join(map(str, hits))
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


def blinks_table(blink_ms, detection, epochs_table, first_s):
    """
    Каждое моргание: номер, время от начала ленты, амплитуда, ширина и
    номера эпох (epoch_number, с 1), чьё окно −200…300 мс или вся эпоха им задеты.
    """
    rows = []
    for number, (time_ms, amplitude, width) in enumerate(
            zip(blink_ms, detection["amplitudes_uv"], detection["widths_ms"]), start=1):
        rows.append(dict(blink=number, time_s=round(time_ms / 1000 - first_s, 3),
                         amplitude_uv=round(float(amplitude), 1), width_ms=round(float(width), 1)))
    table = pd.DataFrame(rows, columns=["blink", "time_s", "amplitude_uv", "width_ms"])
    for name in ("analysis", "epoch"):
        hits = {}
        for epoch_number, ids in zip(epochs_table.epoch_number, epochs_table[f"blink_ids_{name}"]):
            for blink in filter(None, str(ids).split(";")):
                hits.setdefault(int(blink), []).append(str(epoch_number))
        table[f"epochs_{name}_window" if name == "analysis" else "epochs_any_part"] = [
            ";".join(hits.get(number, [])) for number in table.blink]
    return table
