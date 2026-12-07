"""Средняя по людям амплитуда для каждой тройки (центр, направление, контраст) и корреляции с dE."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from config import CONTRASTS, DIRECTIONS
from color_distance import settings as cfg

KEYS = ["center", "direction", "nominal_dE"]


def subject_table(results, de_by_recording, field=cfg.FIELD, sign=cfg.DISTANCE_SIGN):
    """Длинная таблица: одна строка на человека и условие; de_by_recording[(центр, запись)][столбец][ячейка]."""
    rows = []
    for rec in results:
        de = de_by_recording[rec["center"], rec["label"]]
        for direction in DIRECTIONS:
            for nominal in CONTRASTS:
                cell = direction, nominal
                rows.append(dict(center=rec["center"], recording=rec["label"], direction=direction,
                                 nominal_dE=nominal, amplitude=rec[field][cell],
                                 distance=sign * rec[field][cell],
                                 **{column: values[cell] for column, values in de.items()}))
    return pd.DataFrame(rows)


def condition_means(table, de_columns=tuple(cfg.DE_COLUMNS)):
    """Среднее, SD, SEM и число людей для каждой тройки; dE — среднее по людям этой тройки."""
    valid = table[np.isfinite(table.distance)]
    grouped = valid.groupby(KEYS)
    means = grouped.agg(distance=("distance", "mean"), sd=("distance", "std"),
                        n_subjects=("distance", "size"),
                        **{column: (column, "mean") for column in de_columns}).reset_index()
    means["sem"] = means.sd / np.sqrt(means.n_subjects)
    return means


def correlations(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    pearson = stats.pearsonr(x[keep], y[keep])
    spearman = stats.spearmanr(x[keep], y[keep])
    fit = stats.linregress(x[keep], y[keep])
    return dict(n_points=int(keep.sum()), pearson_r=float(pearson[0]), pearson_p=float(pearson[1]),
                spearman_rho=float(spearman[0]), spearman_p=float(spearman[1]),
                slope=float(fit.slope), intercept=float(fit.intercept))


def bootstrap_intervals(table, column, n_boot=cfg.BOOTSTRAP, seed=cfg.SEED):
    """
    95% интервалы r и ρ: испытуемые выбираются с возвращением внутри каждого центра,
    средние по условиям пересчитываются.
    """
    rng = np.random.default_rng(seed)
    values = []
    pieces = []
    for center, part in table.groupby("center"):
        wide = part.pivot_table(index="recording", columns=["direction", "nominal_dE"],
                                values="distance", aggfunc="mean", dropna=False)
        x = part.groupby(["direction", "nominal_dE"])[column].mean().reindex(wide.columns)
        pieces.append((wide.to_numpy(float), x.to_numpy(float)))
    for _ in range(n_boot):
        ys, xs = [], []
        for matrix, x in pieces:
            sample = matrix[rng.integers(0, len(matrix), len(matrix))]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # условие без значений у выборки
                ys.append(np.nanmean(sample, axis=0))
            xs.append(x)
        result = correlations(np.concatenate(xs), np.concatenate(ys))
        values.append((result["pearson_r"], result["spearman_rho"]))
    values = np.asarray(values)
    low, high = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return dict(pearson_r_ci_low=low[0], pearson_r_ci_high=high[0],
                spearman_rho_ci_low=low[1], spearman_rho_ci_high=high[1])


def correlation_table(table, means, de_columns=cfg.DE_COLUMNS, n_boot=cfg.BOOTSTRAP):
    """
    Корреляции по всем 40 условиям, отдельно по центрам и внутри каждой серии
    (центр × направление, 5 уровней); бутстрэп-интервал — для всех условий.
    """
    rows = []
    for column in de_columns:
        scopes = [("all", means)] + [(f"center {c}", p) for c, p in means.groupby("center")]
        scopes += [(f"center {c} {d}", p) for (c, d), p in means.groupby(["center", "direction"])]
        for scope, part in scopes:
            row = dict(dE_column=column, scope=scope, **correlations(part[column], part.distance))
            if scope == "all" and n_boot:
                row.update(bootstrap_intervals(table, column, n_boot))
            rows.append(row)
    return pd.DataFrame(rows)
