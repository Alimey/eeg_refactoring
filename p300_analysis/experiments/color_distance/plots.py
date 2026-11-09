"""Зависимость средней по людям амплитуды от dE: 40 условий, цвет — направление, форма — центр."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from config import DIRECTIONS
from color_distance import settings as cfg


def plot_distance(means, column, label, stats_row, ylabel):
    fig, ax = plt.subplots(figsize=(8.5, 6.5), layout="constrained")
    centers = sorted(means.center.unique())
    span = np.ptp(means[column]) or 1.0
    # Условия с одинаковым dE слегка разнесены по X, чтобы точки не накладывались.
    slots = [(c, d) for c in centers for d in DIRECTIONS]
    offsets = {slot: (i - (len(slots) - 1) / 2) * 0.008 * span for i, slot in enumerate(slots)}
    for (center, direction), part in means.groupby(["center", "direction"]):
        part = part.sort_values(column)
        x = part[column] + offsets[center, direction]
        if cfg.SERIES_LINES:
            ax.plot(x, part.distance, linestyle=cfg.CENTER_LINESTYLES.get(center, "-"),
                    color=cfg.DIRECTION_COLORS[direction], linewidth=1.3, alpha=0.8, zorder=2)
        ax.errorbar(x, part.distance, yerr=part["sem"], fmt=cfg.CENTER_MARKERS.get(center, "o"),
                    color=cfg.DIRECTION_COLORS[direction], markersize=7, capsize=2.5,
                    markeredgecolor="white", markeredgewidth=0.6, elinewidth=1)
    line_x = np.array([means[column].min(), means[column].max()])
    ax.plot(line_x, stats_row["slope"] * line_x + stats_row["intercept"], "--", color="#333333",
            linewidth=1.6, zorder=4)
    text = (f"{stats_row['n_points']} условий\n"
            f"Pearson r = {stats_row['pearson_r']:+.2f} (p = {stats_row['pearson_p']:.2g})\n"
            f"Spearman ρ = {stats_row['spearman_rho']:+.2f} (p = {stats_row['spearman_p']:.2g})")
    if np.isfinite(stats_row.get("pearson_r_ci_low", np.nan)):
        text += (f"\n95% бутстрэп по людям: r [{stats_row['pearson_r_ci_low']:+.2f}; "
                 f"{stats_row['pearson_r_ci_high']:+.2f}]")
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FAFAFA", edgecolor="#DDDDDD"))
    handles = [Line2D([0], [0], marker="o", linestyle="", color=cfg.DIRECTION_COLORS[d], label=d)
               for d in DIRECTIONS]
    handles += [Line2D([0], [0], marker=cfg.CENTER_MARKERS.get(c, "o"),
                       linestyle=cfg.CENTER_LINESTYLES.get(c, "-") if cfg.SERIES_LINES else "",
                       color="#777777", label=f"центр {c}") for c in centers]
    handles.append(Line2D([0], [0], linestyle="--", color="#333333", linewidth=1.6,
                          label="регрессия по всем условиям"))
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=9)
    ax.set_xlabel(label)
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.5, color="#E6E6E6")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Среднее по испытуемым ± SEM для каждой тройки (центр, направление, контраст)",
                 loc="left", fontsize=10)
    return fig
