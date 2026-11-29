"""SNR усреднённых эпох и сравнение вариантов ΔE внутри записи."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind_from_stats

from cam16 import distances, xyz_to_cam16_ucs
from config import CONTRASTS, DIRECTIONS


NOISE_WINDOW_S = (-0.200, 0.0)
DE_DECIMALS = 6
SAMPLE_COLUMNS = ["direction", "nominal_dE", "actual_dE", "n_epochs", "snr_linear"]


def epoch_variants(metadata, records):
    """ΔE фактической пары Reference–Test для каждой сохранённой эпохи."""
    rows = metadata[["direction", "dE", "transition", "test_json_index"]].reset_index(drop=True)
    rows = rows.rename(columns={"dE": "nominal_dE"})
    offsets = {"to_test": -1, "to_reference": 1}
    epoch_pairs = [(int(index) + offsets[transition], int(index))
                   for index, transition in zip(rows.test_json_index, rows.transition)]
    pairs = list(dict.fromkeys(epoch_pairs))

    color_indices = sorted({index for pair in pairs for index in pair})
    if not color_indices:
        return rows.assign(actual_dE=np.nan)
    xyz = []
    for index in color_indices:
        try:
            if not 0 <= index < len(records):
                raise IndexError(index)
            xyz.append([float(records[index][key]) for key in ("X", "Y_tri", "Z")])
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"В timestamps.json у события {index} требуются X, Y_tri и Z") from error

    # Преобразуем каждый уникальный цвет один раз.
    unique, inverse = np.unique(xyz, axis=0, return_inverse=True)
    jab = xyz_to_cam16_ucs(unique)[inverse]
    by_index = dict(zip(color_indices, jab))
    references, tests = zip(*pairs)
    _, corrected = distances([by_index[i] for i in references], [by_index[i] for i in tests])
    by_pair = dict(zip(pairs, np.round(corrected, DE_DECIMALS)))
    return rows.assign(actual_dE=[by_pair[pair] for pair in epoch_pairs])


def snr_samples(signals, times, variants, signal_window):
    """Одна строка на фактический ΔE внутри каждого номинального условия."""
    start, stop = signal_window
    noise_start, noise_stop = NOISE_WINDOW_S
    dt = times[1] - times[0]
    if not 0 <= start < stop or times[-1] < stop - dt / 2 or times[0] > noise_start + dt / 2:
        raise ValueError("Эпохи должны покрывать окна фона и ответа; проверьте SIGNAL_WINDOW_S")
    noise = (times >= noise_start - 1e-12) & (times < noise_stop)
    response = (times >= start) & (times <= stop)
    if not noise.any() or not response.any():
        raise ValueError("В окне фона или ответа нет отсчётов")

    rows = []
    for (direction, nominal, actual), group in variants.groupby(SAMPLE_COLUMNS[:3]):
        erp = signals[group.index.to_numpy()].mean(axis=0)
        noise_power = np.mean(erp[noise] ** 2)
        response_power = np.mean(erp[response] ** 2)
        snr = response_power / noise_power if noise_power > 0 else np.nan
        rows.append((direction, nominal, actual, len(group), snr if np.isfinite(snr) else np.nan))
    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def compare_conditions(samples, alpha):
    """Сводка 20 условий и двусторонние сравнения средних SNR по Уэлчу."""
    if not 0 < alpha < 1:
        raise ValueError("ALPHA должен быть между 0 и 1")

    grouped = samples.groupby(["direction", "nominal_dE"])
    conditions = grouped.agg(
        n_variants=("actual_dE", "size"),
        n_valid_snr=("snr_linear", "count"),
        n_epochs=("n_epochs", "sum"),
        mean_actual_dE=("actual_dE", "mean"),
        mean_snr_linear=("snr_linear", "mean"),
        sd_snr_linear=("snr_linear", "std"),
    )
    conditions = conditions.reindex(pd.MultiIndex.from_product(
        [DIRECTIONS, CONTRASTS], names=["direction", "nominal_dE"],
    ))
    counts = ["n_variants", "n_valid_snr", "n_epochs"]
    conditions[counts] = conditions[counts].fillna(0).astype(int)

    rows = []
    for direction, (first, second) in product(DIRECTIONS, combinations(CONTRASTS, 2)):
        a, b = conditions.loc[(direction, first)], conditions.loc[(direction, second)]
        p = np.nan
        status = "insufficient_variants"
        if min(a.n_valid_snr, b.n_valid_snr) >= 2:
            status = "undefined_test"
            if max(a.sd_snr_linear, b.sd_snr_linear) > 0:
                p = ttest_ind_from_stats(
                    a.mean_snr_linear, a.sd_snr_linear, a.n_valid_snr,
                    b.mean_snr_linear, b.sd_snr_linear, b.n_valid_snr, equal_var=False,
                ).pvalue
        rows.append(dict(direction=direction, nominal_dE_a=first, nominal_dE_b=second,
                         n_a=int(a.n_valid_snr), n_b=int(b.n_valid_snr),
                         mean_snr_a=a.mean_snr_linear, mean_snr_b=b.mean_snr_linear,
                         mean_snr_difference=a.mean_snr_linear - b.mean_snr_linear,
                         p_raw=p, status=status))

    comparisons = pd.DataFrame(rows)
    # Семейство включает все запланированные пары, в том числе недоступные.
    ordered = comparisons.p_raw.dropna().sort_values()
    adjusted = np.maximum.accumulate(ordered.to_numpy() * (len(comparisons) - np.arange(len(ordered))))
    comparisons["p_holm"] = pd.Series(adjusted.clip(0, 1), index=ordered.index)
    tested = comparisons.p_holm.notna()
    comparisons.loc[tested, "status"] = "not_significant"
    comparisons.loc[tested & (comparisons.p_holm < alpha), "status"] = "significant"
    return conditions.reset_index(), comparisons
