"""Измерения SNR на усреднённом ответе участника."""

import numpy as np

from cam16 import distances, xyz_to_cam16_ucs
from peaks import extract_local_peak


NOISE_WINDOW_S = (-0.200, 0.0)
DEFAULT_COMPONENT_WINDOWS = {"P100": (0.060, 0.120), "N145": (0.120, 0.210)}
PEAK_PARAMETERS = {"P100": (1, 100), "N145": (-1, 145)}
DEFAULT_SEED = 20261026
N_RESAMPLES = 99_999
DE_DECIMALS = 6


def epoch_conditions(metadata, records):
    """Находит ΔE пары Reference–Test для каждой сохранённой эпохи."""
    rows = metadata[["direction", "dE", "transition", "test_json_index"]].reset_index(drop=True)
    rows = rows.rename(columns={"dE": "nominal_dE"})
    offsets = {"to_test": -1, "to_reference": 1}
    epoch_pairs = [(int(index) + offsets[transition], int(index))
                   for index, transition in zip(rows.test_json_index, rows.transition)]
    pairs = list(dict.fromkeys(epoch_pairs))

    color_indices = sorted({index for pair in pairs for index in pair})
    if not color_indices:
        return rows.assign(actual_dE=np.nan)
    xyz = []
    for index in color_indices:
        try:
            if not 0 <= index < len(records):
                raise IndexError(index)
            xyz.append([float(records[index][key]) for key in ("X", "Y_tri", "Z")])
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"В timestamps.json у события {index} требуются X, Y_tri и Z") from error

    # Преобразуем каждый уникальный цвет один раз.
    unique, inverse = np.unique(xyz, axis=0, return_inverse=True)
    jab = xyz_to_cam16_ucs(unique)[inverse]
    by_index = dict(zip(color_indices, jab))
    references, tests = zip(*pairs)
    _, corrected = distances([by_index[i] for i in references], [by_index[i] for i in tests])
    by_pair = dict(zip(pairs, np.round(corrected, DE_DECIMALS)))
    return rows.assign(actual_dE=[by_pair[pair] for pair in epoch_pairs])


def snr_windows(times, signal_window, component):
    start, stop = signal_window
    noise_start, noise_stop = NOISE_WINDOW_S
    dt = times[1] - times[0]
    if not 0 <= start < stop or times[-1] < stop - dt / 2 or times[0] > noise_start + dt / 2:
        raise ValueError(f"Эпохи должны покрывать окна фона и ответа; проверьте {component}_WINDOW_S")
    noise = (times >= noise_start - 1e-12) & (times < noise_stop)
    response = (times >= start) & (times < stop)
    if not noise.any() or not response.any():
        raise ValueError("В окне фона или ответа нет отсчётов")
    return response, noise


def power_snr(erp, response, noise):
    noise_power = np.mean(erp[noise] ** 2)
    response_power = np.mean(erp[response] ** 2)
    ratio = response_power / noise_power if noise_power > 0 else np.nan
    return ratio if np.isfinite(ratio) else np.nan


def amplitude_snr(erp, times, noise, component, window):
    polarity, template_latency = PEAK_PARAMETERS[component]
    erp_uv = erp * 1e6
    start, stop = window
    peak_uv, latency_ms = extract_local_peak(
        erp_uv, times * 1000, (start * 1000, stop * 1000),
        sign=1, polarity=polarity, template_latency=template_latency, require_sign=True,
    )
    source = "local_peak"
    if not np.isfinite(peak_uv):
        candidates = np.flatnonzero((times >= start) & (times < stop) & np.isfinite(erp_uv))
        source = "unavailable"
        if len(candidates):
            idx = candidates[np.argmax(polarity * erp_uv[candidates])]
            peak_uv, latency_ms = erp_uv[idx], times[idx] * 1000
            source = "window_extremum"

    noise_rms_uv = np.sqrt(np.mean(erp_uv[noise] ** 2))
    amplitude_uv = polarity * peak_uv
    ratio = amplitude_uv / noise_rms_uv if noise_rms_uv > 0 else np.nan
    return amplitude_uv, latency_ms, noise_rms_uv, ratio if np.isfinite(ratio) else np.nan, source
