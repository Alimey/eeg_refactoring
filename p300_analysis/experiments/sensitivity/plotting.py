"""Четыре матрицы попарных сравнений для одного участника."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from config import CONTRASTS, DIRECTIONS


COLORS = ["#f4f6fa", "#d3d8df", "#c9e3f2", "#07696b"]
CELLS = {"insufficient_variants": 1, "undefined_test": 1, "not_significant": 2, "significant": 3}


def plot_heatmap(conditions, comparisons, center, recording, transition, alpha):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.5), layout="constrained")
    fig.suptitle(f"Чувствительность · {recording} · центр {center}\n{transition}", fontsize=15)
    size = len(CONTRASTS)
    positions = {value: index for index, value in enumerate(CONTRASTS)}

    for axis, direction in zip(axes.flat, DIRECTIONS):
        summary = conditions[conditions.direction == direction].set_index("nominal_dE")
        pairs = comparisons[comparisons.direction == direction]
        colors = np.zeros((size, size))
        labels = np.full((size, size), "", dtype=object)
        ticks = []
        for nominal in CONTRASTS:
            row = summary.loc[nominal]
            index = positions[nominal]
            actual = f"{row.mean_actual_dE:.2f}" if np.isfinite(row.mean_actual_dE) else "—"
            ticks.append(f"{nominal}\n({actual})")
            snr = f"{row.mean_snr_linear:.3g}" if np.isfinite(row.mean_snr_linear) else "—"
            labels[index, index] = f"SNR\n{snr}"
        for row in pairs.itertuples(index=False):
            i, j = positions[row.nominal_dE_a], positions[row.nominal_dE_b]
            colors[i, j] = colors[j, i] = CELLS[row.status]
            labels[i, j] = labels[j, i] = f"{row.p_holm:.2g}" if np.isfinite(row.p_holm) else "—"

        axis.imshow(colors, cmap=ListedColormap(COLORS), vmin=0, vmax=len(COLORS) - 1)
        axis.set_title(direction, fontweight="bold")
        axis.set_xticks(range(size), ticks)
        axis.set_yticks(range(size), ticks)
        axis.set_xlabel("Номинальный ΔE (средний фактический ΔE)")
        axis.tick_params(which="both", length=0)
        axis.set_xticks(np.arange(size + 1) - 0.5, minor=True)
        axis.set_yticks(np.arange(size + 1) - 0.5, minor=True)
        axis.grid(which="minor", color="white", linewidth=1.4)
        for (i, j), label in np.ndenumerate(labels):
            axis.text(j, i, label, ha="center", va="center", fontsize=9,
                      color="white" if colors[i, j] == 3 else "#172438")

    fig.legend(
        handles=[
            Patch(facecolor=COLORS[3], label=f"p Холма < {alpha:g}"),
            Patch(facecolor=COLORS[2], label=f"p Холма ≥ {alpha:g}"),
            Patch(facecolor=COLORS[1], label="Сравнение недоступно"),
        ],
        loc="outside lower center", ncols=3, frameon=False,
    )
    return fig
