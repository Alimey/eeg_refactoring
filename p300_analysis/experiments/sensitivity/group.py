"""Сводка по участникам и парные сравнения соседних контрастов."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from config import CONTRASTS, DIRECTIONS
from sensitivity.analysis import N_RESAMPLES, holm_adjust


CONDITIONS = ["direction", "nominal_dE"]
ADJACENT_CONTRASTS = tuple(zip(CONTRASTS[:-1], CONTRASTS[1:]))


def participant_snr(recording_summaries, participant_ids):
    """Усредняет доступные записи участника отдельно в каждом условии."""
    tables = [
        summary.assign(recording=recording, participant=participant_ids.get(recording, recording))
        for recording, summary in recording_summaries.items()
    ]
    valid = pd.concat(tables, ignore_index=True).dropna(subset=["mean_snr_linear"])
    return valid.groupby(["participant", *CONDITIONS], as_index=False).agg(
        n_recordings=("recording", "size"),
        recordings=("recording", ", ".join),
        actual_dE=("mean_actual_dE", "mean"),
        snr_linear=("mean_snr_linear", "mean"),
    )


def group_curve(participants):
    grid = pd.MultiIndex.from_product([DIRECTIONS, CONTRASTS], names=CONDITIONS)
    curve = participants.groupby(CONDITIONS).agg(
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
