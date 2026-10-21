"""Один фильтр xDAWN и SNR случайных наборов целых Reference–Test пар."""

import hashlib

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DEFAULT_COMPONENT, DIRECTIONS, SUBJECT_COMPONENTS
from xdawn import fit_xdawn


def as_db(values):
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    positive = np.isfinite(values) & (values > 0)
    result[positive] = 10 * np.log10(values[positive])
    return result.item() if result.ndim == 0 else result


def estimate_curve(signals, settings, rng):
    """signals: средние пар в окне SNR; N считается в отдельных EEG-эпохах."""
    ns = sorted({n for n in settings.n_values if n <= 2 * len(signals)})
    if not ns:
        return []
    order = np.array([rng.permutation(len(signals)) for _ in range(settings.repeats)])
    sums = np.cumsum(signals[order], axis=1)
    rows = []
    for n in ns:
        pairs = n // 2
        half = pairs // 2
        first = sums[:, half - 1] / half
        second = (sums[:, pairs - 1] - sums[:, half - 1]) / half
        noise = np.mean(((first - second) / 2) ** 2, axis=1)
        signal = np.mean(((first + second) / 2) ** 2, axis=1) - noise
        ratios = np.full(settings.repeats, np.nan)
        np.divide(signal, noise, out=ratios, where=noise > 0)
        finite = ratios[np.isfinite(ratios)]
        quantiles = np.quantile(finite, [.05, .5, .95]) if len(finite) else [np.nan] * 3
        row = {"n": n, "available_epochs": 2 * len(signals), "repeats": settings.repeats,
               "valid_noise_fraction": len(finite) / settings.repeats,
               "unresolved_fraction": float(np.mean(~np.isfinite(ratios) | (ratios <= 0)))}
        for name, value in zip(("q05", "median", "q95"), quantiles):
            row[f"snr_linear_{name}"] = float(value)
            row[f"snr_db_{name}"] = as_db(value)
        rows.append(row)
    return rows


def analyze(epochs, pairs, center, person_index, recording, contrasts, settings):
    times = epochs.times * 1000.
    start, end = settings.signal_window_ms
    window = (times >= start) & (times <= end)
    if times[0] > start or times[-1] < end or window.sum() < 3:
        raise ValueError(f"Эпохи не покрывают окно SNR {start:g}–{end:g} мс")
    print("  Обучение xDAWN: один раз на запись", flush=True)
    with mne.use_log_level("WARNING"):
        weights, _ = fit_xdawn(epochs)
    component = SUBJECT_COMPONENTS.get((center, person_index), DEFAULT_COMPONENT)
    if not 1 <= component <= len(weights):
        raise ValueError(f"Недоступная компонента xDAWN: {component}")
    projected = np.einsum("c,nct->nt", weights[component - 1], epochs.get_data()[:, :, window])
    paired = (projected[pairs.ref_epoch.to_numpy(dtype=int)]
              + projected[pairs.test_epoch.to_numpy(dtype=int)]) / 2
    rows = []
    cells = list(pairs.groupby(["direction", "dE_nominal"], sort=True))
    for number, ((direction, nominal), cell) in enumerate(cells, 1):
        if direction not in DIRECTIONS or nominal not in CONTRASTS:
            continue
        print(f"  SNR {number}/{len(cells)}: {direction}, метка dE={nominal:g}", flush=True)
        digest = hashlib.sha256(f"{center}/{recording}/{direction}/{nominal:g}".encode()).digest()
        seed = np.random.SeedSequence([settings.seed, *np.frombuffer(digest[:16], dtype="<u4").tolist()])
        indices = pairs.index.get_indexer(cell.index)
        accepted = int(((epochs.metadata.direction == direction) & (epochs.metadata.dE == nominal)).sum())
        for row in estimate_curve(paired[indices], settings, np.random.default_rng(seed)):
            rows.append({"center": center, "recording": recording, "component": component,
                         "direction": direction, "dE_nominal": nominal,
                         "dE": contrasts[(direction, nominal)],
                         "accepted_epochs": accepted, "excluded_epochs": accepted - 2 * len(cell), **row})
    if not rows:
        raise ValueError("Недостаточно полных пар для заданных N; уменьшите n_values в settings.py")
    return pd.DataFrame(rows)
