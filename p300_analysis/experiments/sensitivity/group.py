"""Сводка по участникам и парные сравнения соседних контрастов."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from config import CONTRASTS, DIRECTIONS
from sensitivity.analysis import DEFAULT_SEED, N_RESAMPLES, amplitude_snr, power_snr, snr_windows


CONDITIONS = ["direction", "nominal_dE"]
CONTROL_SOURCE_LEVEL = CONTRASTS[0]
COMPARISON_LEVELS = (0, *CONTRASTS)
ADJACENT_CONTRASTS = tuple(zip(COMPARISON_LEVELS[:-1], COMPARISON_LEVELS[1:]))
N_NOISE_SURROGATES = 64


def recording_erps(signals, epochs):
    """Суммы эпох для ERP и отдельные эпохи первого контраста для контроля."""
    selected = epochs[epochs.direction.isin(DIRECTIONS) & epochs.nominal_dE.isin(CONTRASTS)]
    rows = []
    for (direction, nominal), cell in selected.groupby(CONDITIONS):
        waveforms = signals[cell.index.to_numpy()]
        control_epochs = waveforms if nominal == CONTROL_SOURCE_LEVEL else None
        rows.append((direction, nominal, len(cell), cell.actual_dE.mean(), waveforms.sum(axis=0), control_epochs))
    return pd.DataFrame(rows, columns=[*CONDITIONS, "n_epochs", "actual_dE", "erp_sum", "control_epochs"])


def balanced_noise_erps(epochs, rng):
    """Сокращает общий ответ с помощью равного числа плюсов и минусов."""
    half = len(epochs) // 2
    signs = np.r_[np.ones(half), -np.ones(half), np.zeros(len(epochs) % 2)]
    weights = np.stack([rng.permutation(signs) for _ in range(N_NOISE_SURROGATES)]) / (2 * half)
    return weights @ epochs


def finite_median(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.median(finite) if len(finite) else np.nan


def participant_snr(recordings, participant_ids, component_windows, seed=DEFAULT_SEED):
    """Считает SNR после усреднения всех эпох участника в условии."""
    tables = []
    for recording, (times, conditions) in recordings.items():
        table = conditions.assign(recording=recording, participant=participant_ids.get(recording, recording))
        table["times"] = [times] * len(table)
        tables.append(table)

    rows = []
    rng = np.random.default_rng(seed)
    for (person, direction, nominal), cell in pd.concat(tables).groupby(["participant", *CONDITIONS]):
        times = cell.times.iloc[0]
        if any(not np.array_equal(times, other) for other in cell.times):
            raise ValueError(f"У участника {person} разные временные сетки в записях {', '.join(cell.recording)}")
        n_epochs = int(cell.n_epochs.sum())
        erp = np.stack(cell.erp_sum).sum(axis=0) / n_epochs
        actual_dE = np.average(cell.actual_dE, weights=cell.n_epochs)
        sources = ", ".join(cell.recording)
        controls = None
        if nominal == CONTROL_SOURCE_LEVEL and n_epochs >= 2:
            control_epochs = np.concatenate(cell.control_epochs.to_list())
            controls = balanced_noise_erps(control_epochs, rng)
        for component, window in component_windows.items():
            response, noise = snr_windows(times, window, component)
            snr = power_snr(erp, response, noise)
            amplitude = amplitude_snr(erp, times, noise, component, window)
            rows.append((person, direction, nominal, component, len(cell), sources, n_epochs, actual_dE, snr, *amplitude))
            if controls is not None:
                control_power = finite_median([power_snr(wave, response, noise) for wave in controls])
                control_amplitude = finite_median([
                    amplitude_snr(wave, times, noise, component, window)[3] for wave in controls
                ])
                rows.append((person, direction, 0, component, len(cell), sources, n_epochs - n_epochs % 2, 0,
                             control_power, np.nan, np.nan, np.nan, control_amplitude, "noise_surrogate"))
    columns = [
        "participant", *CONDITIONS, "component", "n_recordings", "recordings", "n_epochs", "actual_dE",
        "snr_linear", "peak_amplitude_uv", "peak_latency_ms", "noise_rms_uv", "snr_amplitude", "peak_source",
    ]
    return pd.DataFrame(rows, columns=columns)


def group_curve(participants):
    grid = pd.MultiIndex.from_product([DIRECTIONS, CONTRASTS], names=CONDITIONS)
    valid = participants.dropna(subset=["snr_linear"])
    curve = valid.groupby(CONDITIONS).agg(
        n_participants=("snr_linear", "size"),
        mean_actual_dE=("actual_dE", "mean"),
        mean_snr_linear=("snr_linear", "mean"),
        sd_snr_linear=("snr_linear", "std"),
    ).reindex(grid)
    curve["n_participants"] = curve.n_participants.fillna(0).astype(int)
    return curve.reset_index()


def adjacent_comparisons(participants, metric, seed):
    """Сравнивает SNR при большем и меньшем ΔE по парным разностям."""
    grid = pd.MultiIndex.from_product([DIRECTIONS, COMPARISON_LEVELS], names=CONDITIONS)
    values = participants.pivot(index="participant", columns=CONDITIONS, values=metric)
    values = values.reindex(columns=grid)
    rng = np.random.default_rng(seed)
    rows = []
    for direction, (lower, higher) in product(DIRECTIONS, ADJACENT_CONTRASTS):
        paired = values[direction][[lower, higher]].dropna()
        differences = paired[higher] - paired[lower]
        p = np.nan
        if len(differences) >= 2:
            p = permutation_test(
                (differences.to_numpy(),), np.mean, permutation_type="samples",
                alternative="two-sided", n_resamples=N_RESAMPLES, batch=1024, random_state=rng,
            ).pvalue
        rows.append(dict(direction=direction, nominal_dE_lower=lower, nominal_dE_higher=higher,
                         n_participants=len(differences), mean_snr_lower=paired[lower].mean(),
                         mean_snr_higher=paired[higher].mean(), mean_snr_difference=differences.mean(),
                         p_raw=p))

    return pd.DataFrame(rows)
