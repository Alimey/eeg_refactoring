"""Четыре матрицы попарных сравнений для одного участника."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
import numpy as np

from config import CONTRASTS, DIRECTIONS


MISSING = "#d3d8df"
DIAGONAL = "#eef3f7"


def plot_heatmap(conditions, comparisons, center, recording, transition, alpha, n_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.5), layout="constrained")
    fig.suptitle(f"Чувствительность · {recording} · центр {center}\n"
                 f"{transition} · {n_epochs} ЭЭГ-эпох на блок", fontsize=15)
    size = len(CONTRASTS)
    positions = {value: index for index, value in enumerate(CONTRASTS)}
    tested = comparisons[comparisons.p_holm.notna()]
    limit = tested.mean_snr_difference.abs().max()
    limit = limit if np.isfinite(limit) and limit > 0 else 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad=MISSING)

    for axis, direction in zip(axes.flat, DIRECTIONS):
        summary = conditions[conditions.direction == direction].set_index("nominal_dE")
        pairs = tested[tested.direction == direction]
        values = np.full((size, size), np.nan)
        labels = np.full((size, size), "—", dtype=object)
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
            change = row.mean_snr_difference
            values[i, j], values[j, i] = change, -change
            star = "*" if row.status == "significant" else ""
            labels[i, j], labels[j, i] = f"{change:+.2g}{star}", f"{-change:+.2g}{star}"

        image = axis.imshow(values, cmap=cmap, norm=norm)
        for index in range(size):
            axis.add_patch(Rectangle((index - 0.5, index - 0.5), 1, 1,
                                     facecolor=DIAGONAL, edgecolor="none"))
        axis.set_title(direction, fontweight="bold")
        axis.set_xticks(range(size), ticks)
        axis.set_yticks(range(size), ticks)
        axis.set_xlabel("Номинальный ΔE (средний фактический ΔE)")
        axis.tick_params(which="both", length=0)
        axis.set_xticks(np.arange(size + 1) - 0.5, minor=True)
        axis.set_yticks(np.arange(size + 1) - 0.5, minor=True)
        axis.set_axisbelow(False)
        axis.grid(which="minor", color="white", linewidth=1.4)
        for (i, j), label in np.ndenumerate(labels):
            color = "white" if abs(values[i, j]) > 0.65 * limit else "#172438"
            axis.text(j, i, label, ha="center", va="center", fontsize=9, color=color, zorder=4)

    fig.colorbar(image, ax=list(axes.flat), shrink=0.72, label="Разность средних SNR (строка − столбец)")
    fig.legend(
        handles=[
            Patch(facecolor=DIAGONAL, label="Средний SNR"),
            Patch(facecolor=MISSING, label="Сравнение недоступно"),
        ],
        title=f"* p Холма < {alpha:g} · разведочный анализ",
        loc="outside lower center", ncols=2, frameon=False,
    )
    return fig
