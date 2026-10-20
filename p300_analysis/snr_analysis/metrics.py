"""Мощность ответа и шума, форма ERP и устойчивость локальных пиков."""

from dataclasses import dataclass

import numpy as np

from peaks import detect_subject_peak_pair, make_adaptive_peak_windows, extract_local_peak


def as_db(value):
    return float(10 * np.log10(value)) if np.isfinite(value) and value > 0 else np.nan


def split_snr(first, second, window):
    mean = (first + second) / 2
    difference = (first - second) / 2
    noise = float(np.mean(difference[window] ** 2))
    observed = float(np.mean(mean[window] ** 2))
    signal = observed - noise
    linear = signal / noise if noise > 0 else np.nan
    return {"signal_power": signal, "noise_power": noise,
            "snr_linear": linear, "snr_db": as_db(linear),
            "unresolved": int(not np.isfinite(linear) or linear <= 0)}


@dataclass
class PeakTemplate:
    sign: float
    p_latency: float
    n_latency: float
    p_window: tuple
    n_window: tuple


def peak_template(erp, times, overrides=None):
    try:
        sign, p, n = detect_subject_peak_pair(erp, times)
        p_window, n_window = make_adaptive_peak_windows(p, n)
    except RuntimeError:
        return None
    if overrides:
        p_window = tuple(overrides.get("p100", p_window))
        n_window = tuple(overrides.get("neg", n_window))
    return PeakTemplate(sign, p, n, p_window, n_window)


def peaks(erp, times, template):
    if template is None:
        return {"p_amp": np.nan, "p_latency": np.nan, "n_amp": np.nan, "n_latency": np.nan}
    pa, pt = extract_local_peak(erp, times, template.p_window, template.sign, +1, template.p_latency)
    na, nt = extract_local_peak(erp, times, template.n_window, template.sign, -1, template.n_latency)
    return {"p_amp": pa, "p_latency": pt, "n_amp": na, "n_latency": nt}


def waveform_metrics(erp, reference, times, window, template, reference_template):
    result = peaks(erp, times, template)
    reference_peaks = peaks(reference, times, reference_template)
    sign = template.sign if template else 1.
    reference_sign = reference_template.sign if reference_template else 1.
    a, b = (erp * sign)[window], (reference * reference_sign)[window]
    result["rmse_uV"] = float(np.sqrt(np.mean((a - b) ** 2)))
    result["shape_r"] = (float(np.corrcoef(a, b)[0, 1])
                         if np.std(a) > 0 and np.std(b) > 0 else np.nan)
    for kind in ("p", "n"):
        result[f"{kind}_found"] = int(np.isfinite(result[f"{kind}_latency"]))
        for measure in ("amp", "latency"):
            key = f"{kind}_{measure}"
            result[f"{key}_error"] = result[key] - reference_peaks[key]
    result["both_found"] = result["p_found"] * result["n_found"]
    return result


def lag1_pair_correlation(pair_signals, window):
    if len(pair_signals) < 4:
        return np.nan
    residuals = pair_signals[:, window] - pair_signals[:, window].mean(axis=0)
    a, b = residuals[:-1].ravel(), residuals[1:].ravel()
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
