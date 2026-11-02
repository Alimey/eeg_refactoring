"""Усреднение N эпох, SNR и показатели VEP для групповых корреляций."""

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS, SUBJECT_COMPONENTS
from component_selection import select_component
from analysis_scope import transition_mode
from xdawn import fit_xdawn
from epoch_count_analysis.correlations import extract_peak_samples, prepare_peak_windows
from epoch_count_analysis.sampling import EPOCH_POLICY, condition_rng, requested_grid, sample_averages


def as_db(values):
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    positive = np.isfinite(values) & (values > 0)
    result[positive] = 10 * np.log10(values[positive])
    return result.item() if result.ndim == 0 else result


METHOD = "response_to_baseline_power_adjacent_transitions_v2"


def time_windows(times, settings):
    for start, end in (settings.signal_window_ms, settings.noise_window_ms):
        if times[0] > start or times[-1] < end:
            raise ValueError(f"Эпохи не покрывают окно {start:g}–{end:g} мс")
    response = (times >= settings.signal_window_ms[0]) & (times <= settings.signal_window_ms[1])
    noise = (times >= settings.noise_window_ms[0]) & (times < settings.noise_window_ms[1])
    if not response.any() or not noise.any():
        raise ValueError("В окне ответа или фона нет отсчётов")
    return response, noise


def summarize_snr(average, times, settings):
    """SNR считается в готовых ERP, по одному ERP на случайный повтор."""
    response, background = time_windows(times, settings)
    signal = np.mean(average[:, response] ** 2, axis=1)
    noise = np.mean(average[:, background] ** 2, axis=1)
    ratios = np.full(len(average), np.nan)
    np.divide(signal, noise, out=ratios, where=noise > 0)
    finite = ratios[np.isfinite(ratios)]
    quantiles = np.quantile(finite, [.05, .5, .95]) if len(finite) else [np.nan] * 3
    row = {"method": METHOD, "repeats": len(average), "valid_noise_fraction": len(finite) / len(average)}
    for name, value in zip(("q05", "median", "q95"), quantiles):
        row[f"snr_linear_{name}"] = float(value)
        row[f"snr_db_{name}"] = as_db(value)
    return row


def estimate_curve(signals, times, settings, rng):
    """Одна строка signals — одна эпоха; SNR вычисляется после усреднения N строк."""
    ns = requested_grid([len(signals)], settings)
    if not ns:
        return []
    return [{"n": n, "used_epochs": min(n, len(signals)), "available_epochs": len(signals),
             "epoch_policy": EPOCH_POLICY, **summarize_snr(average, times, settings)}
            for n, average in sample_averages(signals, ns, settings, rng)]


def analyze(epochs, center, person_index, recording, contrasts, settings):
    times = epochs.times * 1000.
    time_windows(times, settings)
    print("  Обучение xDAWN: один раз на запись", flush=True)
    with mne.use_log_level("WARNING"):
        weights, _ = fit_xdawn(epochs)
    component, component_scores, _ = select_component(
        epochs, weights, SUBJECT_COMPONENTS.get((center, person_index)))
    print(f"  Выбрана компонента xDAWN {component}", flush=True)
    selected = weights[component - 1]
    norm = np.linalg.norm(selected)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Некорректные веса xDAWN")
    projected = np.einsum("c,nct->nt", selected / norm, epochs.get_data())
    rows, signals, peak_samples = [], {}, {}
    peak_error = None
    try:
        windows = prepare_peak_windows(projected.mean(axis=0) * norm * 1e6,
                                       times, (center, person_index))
    except RuntimeError as error:
        windows, peak_error = None, str(error)
    metadata = epochs.metadata.reset_index(drop=True)
    cells = list(metadata.groupby(["direction", "dE"], sort=True))
    for number, ((direction, nominal), cell) in enumerate(cells, 1):
        if direction not in DIRECTIONS or nominal not in CONTRASTS:
            continue
        print(f"  Усреднение и пики {number}/{len(cells)}: {direction}, метка dE={nominal:g}", flush=True)
        signals[(direction, nominal)] = projected[cell.index.to_numpy()]
        key = direction, nominal
        plot_ns = requested_grid([len(signals[key])], settings)
        ns = sorted(set(settings.n_values) | set(plot_ns))
        peak_samples[key] = {}
        snr_cache = {}
        rng = condition_rng(center, recording, direction, nominal, settings)
        for n, average in sample_averages(signals[key], ns, settings, rng):
            used = min(n, len(signals[key]))
            if used not in snr_cache:
                snr_cache[used] = summarize_snr(average, times, settings)
                if windows is not None:
                    peak_samples[key][used] = extract_peak_samples(average * norm * 1e6, times, windows)
            if n not in plot_ns:
                continue
            row = {"n": n, "used_epochs": used, "available_epochs": len(signals[key]),
                   "epoch_policy": EPOCH_POLICY, **snr_cache[used]}
            rows.append({"center": center, "recording": recording, "component": component,
                         "direction": direction, "dE_nominal": nominal,
                         "dE": contrasts[(direction, nominal)], **row})
    if not rows:
        raise ValueError("Нет эпох в заданных направлениях и контрастах")
    data = {"center": center, "recording": recording, "times": times, "signals": signals,
            "contrasts": contrasts, "mean_erp": projected.mean(axis=0),
            "peak_samples": peak_samples, "peak_error": peak_error,
            "component_selection": component_scores.assign(transition_mode=transition_mode()),
            "peak_windows": windows, "component_scale_uv": norm * 1e6,
            "available_epochs": {key: len(values) for key, values in signals.items()}}
    return pd.DataFrame(rows).assign(transition_mode=transition_mode()), data
