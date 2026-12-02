"""Фазовые группы и парная статистика на уровне участников."""

import numpy as np
import pandas as pd
from itertools import product

from scipy.stats import PermutationMethod, wilcoxon


PHASE_CENTERS = {"peak": 0.0, "trough": 180.0}


def label_phases(phase_deg, half_width_deg):
    labels = np.full(len(phase_deg), "outside", dtype=object)
    labels[~np.isfinite(phase_deg)] = "unavailable"
    for name, target in PHASE_CENTERS.items():
        distance = (phase_deg - target + 180) % 360 - 180
        labels[np.abs(distance) <= half_width_deg] = name
    return labels


def subject_contrasts(trials, projected, times_ms, contrasts, directions, min_epochs, pool_directions=False):
    """Усредняет только сопоставимые клетки (направление × переход)."""
    rows, waveforms, used_indices = [], {}, []
    for direction, contrast in product(["all"] if pool_directions else directions, contrasts):
        cell = trials[trials["nominal_de"] == contrast]
        if not pool_directions:
            cell = cell[cell["direction"] == direction]
        counts = dict.fromkeys(PHASE_CENTERS, 0)
        values = {name: [] for name in PHASE_CENTERS}
        waves = {name: [] for name in PHASE_CENTERS}
        n_strata = 0
        for _, stratum in cell.groupby(["direction", "transition"], sort=False):
            groups = {name: stratum[stratum["phase_group"] == name] for name in PHASE_CENTERS}
            if any(len(group) < min_epochs for group in groups.values()):
                continue
            n_strata += 1
            for name, group in groups.items():
                values[name].append(group["p1_normalized"].mean())
                waves[name].append(projected[group.index].mean(axis=0))
                counts[name] += len(group)
                used_indices.extend(group.index)
        row = dict(direction=direction, nominal_de=contrast, n_strata=n_strata, n_epochs=len(cell),
                   n_phase_unavailable=int((cell["phase_group"] == "unavailable").sum()))
        for name in PHASE_CENTERS:
            row[f"n_{name}_available"] = int((cell["phase_group"] == name).sum())
            row[f"n_{name}_used"] = counts[name]
            row[f"mean_{name}"] = float(np.mean(values[name])) if n_strata else np.nan
        row["peak_minus_trough"] = row["mean_peak"] - row["mean_trough"]
        rows.append(row)
        if n_strata:
            waveforms[(direction, contrast)] = (times_ms, np.mean(waves["peak"], axis=0),
                                   np.mean(waves["trough"], axis=0))
    return rows, waveforms, used_indices


def summarize(subjects, group_by=("direction", "nominal_de")):
    rows = []
    for keys, group in subjects.groupby(list(group_by), sort=False):
        paired = group.dropna(subset=["peak_minus_trough"])
        differences = paired["peak_minus_trough"].to_numpy()
        statistic = p_value = np.nan
        if len(differences) >= 2:
            if np.any(differences):
                test = wilcoxon(
                    differences, alternative="two-sided",
                    method=PermutationMethod(n_resamples=np.inf),
                )
                statistic, p_value = test.statistic, test.pvalue
            else:
                statistic, p_value = 0.0, 1.0
        rows.append(dict(
            **dict(zip(group_by, keys)), n_subjects_total=len(group), n_subjects_paired=len(paired),
            n_epochs=int(group["n_epochs"].sum()),
            n_phase_unavailable=int(group["n_phase_unavailable"].sum()),
            n_peak_available=int(group["n_peak_available"].sum()),
            n_trough_available=int(group["n_trough_available"].sum()),
            n_peak_used=int(group["n_peak_used"].sum()),
            n_trough_used=int(group["n_trough_used"].sum()),
            mean_peak=paired["mean_peak"].mean(), mean_trough=paired["mean_trough"].mean(),
            peak_minus_trough=paired["peak_minus_trough"].mean(),
            median_peak_minus_trough=np.median(differences) if len(differences) else np.nan,
            wilcoxon_w=statistic, p_value=p_value,
        ))
    summary = pd.DataFrame(rows)
    tested = summary["p_value"].dropna().sort_values()
    summary["p_holm"] = np.nan
    if len(tested):
        adjusted = np.maximum.accumulate(tested.to_numpy() * np.arange(len(tested), 0, -1))
        summary.loc[tested.index, "p_holm"] = np.minimum(adjusted, 1)
    return summary
