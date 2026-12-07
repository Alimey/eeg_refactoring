"""Зависимость средней по людям амплитуды от dE: 40 условий, цвет — направление, форма — центр."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from config import DIRECTIONS
from color_distance import settings as cfg


def _fit_line(ax, x, row, **style):
    xs = np.array([np.min(x), np.max(x)])
    return ax.plot(xs, row["slope"] * xs + row["intercept"], **style)[0]


def plot_distance(means, column, label, column_stats, ylabel):
    """
    40 условий: точки — среднее ± SEM; тонкие линии — регрессии внутри каждой серии
    (центр × направление), толстый пунктир — регрессия по всем условиям.
    Коэффициенты — в легенде.
    """
    stats_by_scope = column_stats.set_index("scope")
    overall = stats_by_scope.loc["all"]
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    centers = sorted(means.center.unique())
    span = np.ptp(means[column]) or 1.0
    # Условия с одинаковым dE слегка разнесены по X, чтобы точки не накладывались.
    slots = [(c, d) for c in centers for d in DIRECTIONS]
    offsets = {slot: (i - (len(slots) - 1) / 2) * 0.008 * span for i, slot in enumerate(slots)}
    handles = []
    for center in centers:
        for direction in DIRECTIONS:
            part = means[(means.center == center) & (means.direction == direction)].sort_values(column)
            if part.empty:
                continue
            color = cfg.DIRECTION_COLORS[direction]
            linestyle = cfg.CENTER_LINESTYLES.get(center, "-")
            marker = cfg.CENTER_MARKERS.get(center, "o")
            ax.errorbar(part[column] + offsets[center, direction], part.distance, yerr=part["sem"],
                        fmt=marker, color=color, markersize=7, capsize=2.5, markeredgecolor="white",
                        markeredgewidth=0.6, elinewidth=1, zorder=3)
            text = f"{direction}, центр {center}"
            scope = f"center {center} {direction}"
            if cfg.SERIES_LINES and scope in stats_by_scope.index:
                row = stats_by_scope.loc[scope]
                _fit_line(ax, part[column], row, color=color, linestyle=linestyle, linewidth=1.4,
                          alpha=0.85, zorder=2)
                text += f": r = {row.pearson_r:+.2f}, ρ = {row.spearman_rho:+.2f}, k = {row.slope:.3g}"
            handles.append(Line2D([0], [0], color=color, marker=marker, markersize=6,
                                  linestyle=linestyle if cfg.SERIES_LINES else "", label=text))
    _fit_line(ax, means[column], overall, color="#222222", linestyle="--", linewidth=3.2, zorder=4)
    handles.append(Line2D([0], [0], color="#222222", linestyle="--", linewidth=3.2,
                          label=f"все {int(overall.n_points)} условий: r = {overall.pearson_r:+.2f}, "
                                f"ρ = {overall.spearman_rho:+.2f}, k = {overall.slope:.3g}"))
    text = (f"Все условия: p(r) = {overall.pearson_p:.2g}, p(ρ) = {overall.spearman_p:.2g}")
    if np.isfinite(overall.get("pearson_r_ci_low", np.nan)):
        text += (f"\n95% бутстрэп по людям: r [{overall.pearson_r_ci_low:+.2f}; "
                 f"{overall.pearson_r_ci_high:+.2f}]")
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FAFAFA", edgecolor="#DDDDDD"))
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9,
              title="Регрессии: r — Пирсон, ρ — Спирмен, k — наклон", title_fontsize=9)
    ax.set_xlabel(label)
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.5, color="#E6E6E6")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Среднее по испытуемым ± SEM для каждой тройки (центр, направление, контраст)",
                 loc="left", fontsize=10)
    return fig
