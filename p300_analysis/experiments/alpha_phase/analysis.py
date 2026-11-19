"""Фазовые группы и парная статистика на уровне участников."""

import numpy as np
import pandas as pd
from scipy.stats import permutation_test


PHASE_CENTERS = {"peak": 90.0, "trough": 270.0}


def label_phases(phase_deg, half_width_deg):
    labels = np.full(len(phase_deg), "outside", dtype=object)
    labels[~np.isfinite(phase_deg)] = "unavailable"
    for name, target in PHASE_CENTERS.items():
        distance = (phase_deg - target + 180) % 360 - 180
        labels[np.abs(distance) <= half_width_deg] = name
    return labels


def subject_contrasts(trials, projected, times_ms, contrasts, min_epochs):
    """Усредняет только сопоставимые клетки (направление × переход)."""
    rows, waveforms, used_indices = [], {}, []
    for contrast in contrasts:
        cell = trials[trials["nominal_de"] == contrast]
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
        row = dict(nominal_de=contrast, n_strata=n_strata, n_epochs=len(cell),
                   n_phase_unavailable=int((cell["phase_group"] == "unavailable").sum()))
        for name in PHASE_CENTERS:
            row[f"n_{name}_available"] = int((cell["phase_group"] == name).sum())
            row[f"n_{name}_used"] = counts[name]
            row[f"mean_{name}"] = float(np.mean(values[name])) if n_strata else np.nan
        row["peak_minus_trough"] = row["mean_peak"] - row["mean_trough"]
        rows.append(row)
        if n_strata:
            waveforms[contrast] = (times_ms, np.mean(waves["peak"], axis=0),
                                   np.mean(waves["trough"], axis=0))
    return rows, waveforms, used_indices


def summarize(subjects):
    rows = []
    for contrast, group in subjects.groupby("nominal_de", sort=True):
        paired = group.dropna(subset=["peak_minus_trough"])
        differences = paired["peak_minus_trough"].to_numpy()
        p_value = np.nan
        if len(differences) >= 2:
            p_value = permutation_test(
                (differences,), np.mean, permutation_type="samples",
                n_resamples=np.inf, alternative="two-sided",
            ).pvalue
        rows.append(dict(
            nominal_de=contrast, n_subjects_total=len(group), n_subjects_paired=len(paired),
            n_epochs=int(group["n_epochs"].sum()),
            n_phase_unavailable=int(group["n_phase_unavailable"].sum()),
            n_peak_available=int(group["n_peak_available"].sum()),
            n_trough_available=int(group["n_trough_available"].sum()),
            n_peak_used=int(group["n_peak_used"].sum()),
            n_trough_used=int(group["n_trough_used"].sum()),
            mean_peak=paired["mean_peak"].mean(), mean_trough=paired["mean_trough"].mean(),
            peak_minus_trough=paired["peak_minus_trough"].mean(),
            p_value=p_value,
        ))
    summary = pd.DataFrame(rows)
    tested = summary["p_value"].dropna().sort_values()
    summary["p_holm"] = np.nan
    if len(tested):
        adjusted = np.maximum.accumulate(tested.to_numpy() * np.arange(len(tested), 0, -1))
        summary.loc[tested.index, "p_holm"] = np.minimum(adjusted, 1)
    return summary
