"""Кривые двух переходов на одном холсте с отмеченными P100 и N145."""

import math

import matplotlib.pyplot as plt
import numpy as np

from transition_comparison.settings import (PLOT_WINDOW_MS, TRANSITION_COLORS,
                                            TRANSITION_LABELS, TRANSITIONS)

VIEW_TITLES = {"all": "Все направления", "+a": "+a", "-a": "−a", "+b": "+b", "-b": "−b"}


def _ms(value):
    return "—" if not np.isfinite(value) else f"{value:.0f}"


def draw_panel(ax, entry, view, title, sem=None, count_label="эпох"):
    """Обе кривые одного вида; ▲ — P100, ▼ — N145."""
    times = entry["times"]
    shown = (times >= PLOT_WINDOW_MS[0]) & (times <= PLOT_WINDOW_MS[1])
    ax.axhline(0, color="#AAAAAA", linewidth=0.7)
    ax.axvline(0, color="#AAAAAA", linewidth=0.7, linestyle=":")
    for transition in TRANSITIONS:
        key = transition, view
        if key not in entry["waves"]:
            continue
        color = TRANSITION_COLORS[transition]
        wave = entry["waves"][key]
        peaks = entry["peaks"][key]
        label = (f"{TRANSITION_LABELS[transition]} ({count_label}: {entry['counts'][key]}) · "
                 f"P100 {_ms(peaks['p100_ms'])}, N145 {_ms(peaks['n145_ms'])} мс")
        ax.plot(times[shown], wave[shown], color=color, linewidth=1.8, label=label)
        if sem is not None and key in sem:
            ax.fill_between(times[shown], (wave - sem[key])[shown], (wave + sem[key])[shown],
                            color=color, alpha=0.15, linewidth=0)
        for name, marker in (("p100", "^"), ("n145", "v")):
            if np.isfinite(peaks[f"{name}_ms"]):
                ax.plot(peaks[f"{name}_ms"], peaks[f"{name}_uv"], marker, color=color,
                        markersize=8, markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.set_xlim(*PLOT_WINDOW_MS)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(True, linewidth=0.5, color="#E6E6E6")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")


def plot_grid(panels, suptitle, ylabel, sem=None, count_label="эпох", ncols=3):
    """panels: [(entry, view, title)]."""
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows),
                             squeeze=False, layout="constrained")
    for ax, (entry, view, title) in zip(axes.flat, panels):
        draw_panel(ax, entry, view, title, sem=entry.get("sem") if sem is None else sem,
                   count_label=count_label)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.supxlabel("Время после смены цвета, мс")
    fig.supylabel(ylabel)
    fig.suptitle(f"{suptitle}\n▲ P100   ▼ N145", fontweight="bold")
    return fig
