"""STRESS со свободным масштабом без сдвига; корреляции по тем же парам."""

import numpy as np
import pandas as pd
from scipy import stats


def stress_statistics(x, y):
    """100 sqrt(Σ(x−F y)² / Σ(F y)²), F = Σx² / Σxy; неотрицательные расстояния."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("STRESS: нужны два одномерных массива одинаковой длины")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result = dict(stress=np.nan, stress_scale=np.nan, stress_status="ok", n_points=len(x))
    if len(x) < 3:
        return dict(result, stress_status="too_few_pairs")
    if (x < 0).any() or (y < 0).any():
        return dict(result, stress_status="negative_distance")
    x_scale, y_scale = np.max(x), np.max(y)
    if x_scale == 0 or y_scale == 0:
        return dict(result, stress_status="zero_vector")
    a, b = x / x_scale, y / y_scale
    dot = float(a @ b)
    if dot == 0:
        return dict(result, stress=100., stress_status="orthogonal_vectors")
    factor = float((a @ a) / dot)
    scaled_b = factor * b
    value = 100 * np.linalg.norm(a - scaled_b) / np.linalg.norm(scaled_b)
    return dict(result, stress=float(np.clip(value, 0, 100)),
                stress_scale=float(factor * (x_scale / y_scale)))


def paired_statistics(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    result = stress_statistics(x, y)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result.update(pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan,
                  spearman_p=np.nan, slope=np.nan, intercept=np.nan)
    if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        fit = stats.linregress(x, y)
        rho, p = stats.spearmanr(x, y)
        result.update(pearson_r=float(fit.rvalue), pearson_p=float(fit.pvalue),
                      spearman_rho=float(rho), spearman_p=float(p),
                      slope=float(fit.slope), intercept=float(fit.intercept))
    return result


def metrics_table(means, columns):
    scopes = [("all", means)] + [(f"center {c}", part) for c, part in means.groupby("center")]
    scopes += [(f"center {c} {d}", part) for (c, d), part in means.groupby(["center", "direction"])]
    return pd.DataFrame([
        dict(dE_column=column, scope=scope, **paired_statistics(part[column], part.distance))
        for column in columns for scope, part in scopes
    ])
