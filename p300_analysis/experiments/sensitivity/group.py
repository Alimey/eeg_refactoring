"""Сводка по участникам и парные сравнения соседних контрастов."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from config import CONTRASTS, DIRECTIONS
from sensitivity.analysis import N_RESAMPLES, holm_adjust, power_snr, snr_windows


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


def participant_snr(recordings, participant_ids, signal_window):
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
        snr = power_snr(erp, *snr_windows(times, signal_window))
        actual_dE = np.average(cell.actual_dE, weights=cell.n_epochs)
        rows.append((person, direction, nominal, len(cell), ", ".join(cell.recording), n_epochs, actual_dE, snr))
    columns = ["participant", *CONDITIONS, "n_recordings", "recordings", "n_epochs", "actual_dE", "snr_linear"]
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


def adjacent_comparisons(participants, alpha, seed):
    """Сравнивает SNR при большем и меньшем ΔE по парным разностям."""
    grid = pd.MultiIndex.from_product([DIRECTIONS, CONTRASTS], names=CONDITIONS)
    values = participants.pivot(index="participant", columns=CONDITIONS, values="snr_linear")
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

    comparisons = pd.DataFrame(rows)
    comparisons["p_holm"] = holm_adjust(comparisons.p_raw)
    tested = comparisons.p_holm.notna()
    comparisons["status"] = "insufficient_participants"
    comparisons.loc[tested, "status"] = "not_significant"
    comparisons.loc[tested & (comparisons.p_holm < alpha), "status"] = "significant"
    return comparisons
