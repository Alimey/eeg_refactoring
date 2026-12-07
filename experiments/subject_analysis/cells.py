"""Проверка отдельных ячеек «направление × уровень dE»: кривые, пики и надёжность."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AMP_COLOR, CONTRASTS, DIRECTIONS, NEG_COLOR
from peaks import extract_local_peak
from subject_analysis.settings import CELL_BOOTSTRAP, CELL_EDGE_MS, CELL_OUTLIER_Z, CELL_SEED

PEAKS = (("p100", "p100_window", "p100_template", +1), ("n145", "neg_window", "neg_template", -1))


def _near_edge(latency, window):
    return bool(np.isfinite(latency) and min(abs(latency - window[0]), abs(latency - window[1])) <= CELL_EDGE_MS)


def _loo_prediction(x, y, i, use):
    """Линейный прогноз точки i по остальным используемым точкам направления."""
    keep = use & np.isfinite(y) & (np.arange(len(y)) != i)
    if keep.sum() < 3:
        return np.nan
    slope, intercept = np.polyfit(x[keep], y[keep], 1)
    return float(slope * x[i] + intercept)


def _robust_scale(values):
    values = values[np.isfinite(values)]
    return 1.4826 * float(np.median(np.abs(values - np.median(values)))) if len(values) else np.nan


def trend_outliers(x, y, scale, threshold=CELL_OUTLIER_Z):
    """
    Прогнозы и z по тренду остальных уровней одного направления.

    Самая отклонившаяся ячейка с |z| > threshold исключается из тренда, и прогнозы
    остальных пересчитываются — так один выброс не помечает соседей.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    use = np.isfinite(y)
    pred, z = np.full(len(y), np.nan), np.full(len(y), np.nan)
    while True:
        for i in np.flatnonzero(use):
            pred[i] = _loo_prediction(x, y, i, use)
            z[i] = (y[i] - pred[i]) / scale if scale else np.nan
        candidates = np.flatnonzero(use & np.isfinite(z))
        # Для прогноза каждой оставшейся точки нужно минимум три других.
        if use.sum() <= 4 or not len(candidates):
            break
        worst = candidates[np.argmax(np.abs(z[candidates]))]
        if abs(z[worst]) <= threshold:
            break
        use[worst] = False
    return pred, z


def cell_diagnostics(epochs, diagnostic, contrast, n_boot=CELL_BOOTSTRAP, seed=CELL_SEED):
    """
    Таблица ячеек и их средние кривые (знак компоненты учтён), мкВ.

    Для каждой ячейки: число эпох, амплитуда и латентность пиков, пик у границы
    окна, бутстрэп-интервал 95% по эпохам, прогноз по линейному тренду остальных
    уровней dE того же направления и устойчивый z отклонения от него.
    Ячейка подозрительна, если |z| > CELL_OUTLIER_Z, пик у границы окна или не найден.
    """
    times = diagnostic["times"]
    sign = diagnostic["sign"]
    projected = np.einsum("c,nct->nt", diagnostic["spatial_filter"], epochs.get_data(copy=False)) * 1e6
    metadata = epochs.metadata.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows, waves = [], {}
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            index = np.flatnonzero(((metadata.direction == direction) & (metadata.dE == nominal)).to_numpy())
            row = dict(direction=direction, nominal_dE=nominal, dE=contrast[direction, nominal],
                       n_epochs=len(index))
            if len(index):
                mean = projected[index].mean(axis=0)
                waves[direction, nominal] = mean * sign
            for name, window_key, template_key, polarity in PEAKS:
                window, template = diagnostic[window_key], diagnostic[template_key]
                amp = lat = np.nan
                low = high = missing = np.nan
                if len(index):
                    amp, lat = extract_local_peak(mean, times, window, sign, polarity, template)
                    if n_boot:
                        boot = np.array([extract_local_peak(
                            projected[rng.choice(index, len(index))].mean(axis=0),
                            times, window, sign, polarity, template)[0] for _ in range(n_boot)])
                        missing = float(np.mean(~np.isfinite(boot)))
                        if np.isfinite(boot).any():
                            low, high = np.nanpercentile(boot, [2.5, 97.5])
                row.update({f"{name}_uv": amp, f"{name}_ms": lat, f"{name}_near_edge": _near_edge(lat, window),
                            f"{name}_ci_low": low, f"{name}_ci_high": high, f"{name}_boot_missing": missing})
            rows.append(row)
    table = pd.DataFrame(rows)
    for name, *_ in PEAKS:
        # Масштаб — типичное отклонение ячейки от тренда своего направления у человека.
        first = []
        for _, part in table.groupby("direction"):
            x, y = part.dE.to_numpy(float), part[f"{name}_uv"].to_numpy(float)
            use = np.isfinite(y)
            first += [y[i] - _loo_prediction(x, y, i, use) for i in range(len(y))]
        scale = _robust_scale(np.asarray(first, float))
        table[f"{name}_trend"] = table[f"{name}_z"] = np.nan
        for _, part in table.groupby("direction"):
            pred, z = trend_outliers(part.dE.to_numpy(float), part[f"{name}_uv"].to_numpy(float), scale)
            table.loc[part.index, f"{name}_trend"] = pred
            table.loc[part.index, f"{name}_z"] = z
        table[f"{name}_outlier"] = table[f"{name}_z"].abs() > CELL_OUTLIER_Z
        table[f"{name}_suspicious"] = (table[f"{name}_outlier"] | table[f"{name}_near_edge"]
                                       | ~np.isfinite(table[f"{name}_uv"]))
    return table, waves


def plot_cell_waveforms(table, waves, diagnostic, title):
    """Сетка: строки — направления, столбцы — уровни dE; подозрительные ячейки выделены."""
    times = diagnostic["times"]
    shown = (times >= -50) & (times <= 300)
    fig, axes = plt.subplots(len(DIRECTIONS), len(CONTRASTS), figsize=(3.2 * len(CONTRASTS), 2.4 * len(DIRECTIONS)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    sign = diagnostic["sign"]
    for (direction, nominal), ax in zip([(d, c) for d in DIRECTIONS for c in CONTRASTS], axes.flat):
        row = table[(table.direction == direction) & (table.nominal_dE == nominal)].iloc[0]
        ax.axvspan(*diagnostic["p100_window"], color=AMP_COLOR, alpha=0.12)
        ax.axvspan(*diagnostic["neg_window"], color=NEG_COLOR, alpha=0.12)
        ax.axhline(0, color="#AAAAAA", linewidth=0.6)
        ax.plot(times[shown], diagnostic["erp"][shown], color="#BBBBBB", linewidth=1, label="Все эпохи")
        if (direction, nominal) in waves:
            ax.plot(times[shown], waves[direction, nominal][shown], color="#222222", linewidth=1.3, label="Ячейка")
        for name, color in (("p100", AMP_COLOR), ("n145", NEG_COLOR)):
            if np.isfinite(row[f"{name}_uv"]):
                ax.plot(row[f"{name}_ms"], row[f"{name}_uv"] * sign, "o", color=color, markersize=5)
        suspicious = bool(row.p100_suspicious or row.n145_suspicious)
        ax.set_title(f"{direction} · dE {row.dE:.1f} · n={row.n_epochs}", fontsize=8.5,
                     color="#C0392B" if suspicious else "#333333",
                     fontweight="bold" if suspicious else "normal")
        if suspicious:
            for spine in ax.spines.values():
                spine.set_edgecolor("#C0392B")
                spine.set_linewidth(1.5)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.supxlabel("Время после смены цвета, мс")
    fig.supylabel("Амплитуда xDAWN, мкВ")
    fig.suptitle(f"{title}\nКрасные — пик не найден, у границы окна или |z| > {CELL_OUTLIER_Z:g} от тренда направления",
                 fontsize=11)
    return fig
