"""Сводка по участникам и парные сравнения соседних контрастов."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from config import CONTRASTS, DIRECTIONS
from sensitivity.analysis import N_RESAMPLES, amplitude_snr, power_snr, snr_windows


CONDITIONS = ["direction", "nominal_dE"]
ADJACENT_CONTRASTS = tuple(zip(CONTRASTS[:-1], CONTRASTS[1:]))


def recording_erps(signals, epochs):
    """Суммы всех эпох каждого условия, достаточные для общего ERP."""
    selected = epochs[epochs.direction.isin(DIRECTIONS) & epochs.nominal_dE.isin(CONTRASTS)]
    rows = [
        (direction, nominal, len(cell), cell.actual_dE.mean(), signals[cell.index.to_numpy()].sum(axis=0))
        for (direction, nominal), cell in selected.groupby(CONDITIONS)
    ]
    return pd.DataFrame(rows, columns=[*CONDITIONS, "n_epochs", "actual_dE", "erp_sum"])


def participant_snr(recordings, participant_ids, component_windows):
    """Считает SNR после усреднения всех эпох участника в условии."""
    tables = []
    for recording, (times, conditions) in recordings.items():
        table = conditions.assign(recording=recording, participant=participant_ids.get(recording, recording))
        table["times"] = [times] * len(table)
        tables.append(table)

    rows = []
    for (person, direction, nominal), cell in pd.concat(tables).groupby(["participant", *CONDITIONS]):
        times = cell.times.iloc[0]
        if any(not np.array_equal(times, other) for other in cell.times):
            raise ValueError(f"У участника {person} разные временные сетки в записях {', '.join(cell.recording)}")
        n_epochs = int(cell.n_epochs.sum())
        erp = np.stack(cell.erp_sum).sum(axis=0) / n_epochs
        actual_dE = np.average(cell.actual_dE, weights=cell.n_epochs)
        sources = ", ".join(cell.recording)
        for component, window in component_windows.items():
            response, noise = snr_windows(times, window, component)
            snr = power_snr(erp, response, noise)
            amplitude = amplitude_snr(erp, times, noise, component, window)
            rows.append((person, direction, nominal, component, len(cell), sources, n_epochs, actual_dE, snr, *amplitude))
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


def combine_participants(center_tables, participant_ids):
    """Различает имена папок разных центров и учитывает явно связанные записи."""
    shared_ids = {key: label for key, label in participant_ids.items() if isinstance(key, tuple)}
    tables = []
    for center, participants in center_tables.items():
        explicit = {label for (source_center, _), label in shared_ids.items() if source_center == center}
        pooled_ids = [f"shared/{person}" if person in explicit else f"center_{center}/{person}"
                      for person in participants.participant]
        tables.append(participants.assign(center=center, center_participant=participants.participant,
                                          participant=pooled_ids))
    return pd.concat(tables, ignore_index=True)


def adjacent_comparisons(participants, metric, seed):
    """Сравнивает SNR при большем и меньшем ΔE по парным разностям."""
    grid = pd.MultiIndex.from_product([DIRECTIONS, CONTRASTS], names=CONDITIONS)
    combined = "center" in participants.columns
    index = ["participant", "center"] if combined else "participant"
    values = participants.pivot(index=index, columns=CONDITIONS, values=metric)
    values = values.reindex(columns=grid)
    rng = np.random.default_rng(seed)
    rows = []
    for direction, (lower, higher) in product(DIRECTIONS, ADJACENT_CONTRASTS):
        paired = values[direction][[lower, higher]].dropna()
        if combined:
            paired = paired.groupby(level="participant").mean()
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
