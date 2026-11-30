"""Групповая зависимость SNR от ΔE и хитмапа соседних контрастов."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

from config import DIRECTIONS
from sensitivity.group import ADJACENT_CONTRASTS, COMPARISON_LEVELS
MISSING = "#d3d8df"


def plot_group_curve(curve, scope, transition):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, layout="constrained")
    fig.suptitle(f"SNR от контраста · {scope}\n{transition} · среднее по участникам ± SD")
    for axis, direction in zip(axes.flat, DIRECTIONS):
        rows = curve[curve.direction == direction]
        axis.set_title(direction, fontweight="bold")
        axis.grid(axis="y", color="#e4e9ef")
        axis.set_axisbelow(True)
        axis.plot(rows.mean_actual_dE, rows.mean_snr_linear, "o-", color="#126f9a")
        spread = rows[rows.sd_snr_linear.notna()]
        axis.errorbar(spread.mean_actual_dE, spread.mean_snr_linear, yerr=spread.sd_snr_linear,
                      fmt="none", color="#126f9a", capsize=4)
        available = rows[rows.n_participants > 0]
        axis.set_xticks(available.mean_actual_dE, [
            f"{row.mean_actual_dE:.2f}\n({row.nominal_dE})"
            for row in available.itertuples(index=False)
        ])
        if available.empty:
            axis.text(.5, .5, "Нет данных", ha="center", transform=axis.transAxes)
    fig.supxlabel("Фактическое ΔE (номинальное в скобках)")
    fig.supylabel("SNR по мощности")
    return fig


def plot_n145_curves(curves, title, transition, ylabel="Амплитудный SNR N145", *, show_control=True):
    fig, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    fig.suptitle(f"{title}\n{transition}")
    axis.set_xlabel("Номинальный ΔE")
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", color="#e4e9ef")
    axis.set_axisbelow(True)
    measured_levels = COMPARISON_LEVELS[1:]
    ticks = COMPARISON_LEVELS if show_control else measured_levels
    axis.set_xticks(ticks, [
        "0\n(контроль)" if level == 0 else str(level) for level in ticks
    ])

    markers = ("o", "s", "^", "D")
    colors = plt.get_cmap("tab10").colors
    for index, (label, values) in enumerate(curves):
        cycle, color_index = divmod(index, len(colors))
        marker, color = markers[cycle % len(markers)], colors[color_index]
        axis.plot(measured_levels, values.reindex(measured_levels), marker=marker, color=color, label=str(label))
        control = values.get(0, np.nan)
        if show_control and np.isfinite(control):
            axis.plot(0, control, marker=marker, color=color, markerfacecolor="white")

    axis.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
    return fig


def plot_group_heatmap(comparisons, scope, transition, metric_label):
    index = ["direction", "nominal_dE_lower", "nominal_dE_higher"]
    by_pair = comparisons.set_index(index)
    values = np.full((len(DIRECTIONS), len(ADJACENT_CONTRASTS)), np.nan)
    labels = np.empty_like(values, dtype=object)
    for i, direction in enumerate(DIRECTIONS):
        for j, (lower, higher) in enumerate(ADJACENT_CONTRASTS):
            row = by_pair.loc[(direction, lower, higher)]
            difference = row.mean_snr_difference
            values[i, j] = difference
            effect = f"{difference:+.2f}" if np.isfinite(difference) else "—"
            p = f"{row.p_raw:.3g}" if np.isfinite(row.p_raw) else "—"
            labels[i, j] = f"{effect}\np = {p}\nn = {int(row.n_participants)}"

    available = values[np.isfinite(values)]
    limit = max(np.abs(available), default=0) or 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu").with_extremes(bad=MISSING)
    fig, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    fig.suptitle(f"Соседние контрасты · {scope} · {metric_label}\n{transition}")
    image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    axis.set_yticks(range(len(DIRECTIONS)), DIRECTIONS)
    axis.set_xticks(range(len(ADJACENT_CONTRASTS)),
                    [f"{lower} → {higher}" for lower, higher in ADJACENT_CONTRASTS])
    axis.set_xlabel("Номинальный ΔE · 0 — шумовой контроль")
    axis.tick_params(length=0)
    for (i, j), label in np.ndenumerate(labels):
        color = "white" if abs(values[i, j]) > .65 * limit else "#172438"
        axis.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(image, ax=axis, shrink=.95, label="Средняя разность SNR (больший ΔE − меньший ΔE)")
    fig.legend(handles=[Patch(facecolor=MISSING, label="Сравнение недоступно")],
               title="n — число участников с обоими контрастами",
               loc="outside lower center", frameon=False)
    return fig
