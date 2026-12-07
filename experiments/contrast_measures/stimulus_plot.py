"""Изменение яркости тестовых стимулов в зависимости от dE (без ЭЭГ)."""

import matplotlib.pyplot as plt
import numpy as np

from config import CONTRAST_LABEL, DIRECTIONS
from contrast_measures.settings import DIRECTION_COLORS


def plot_luminance_vs_de(table):
    """Одна панель на центр: ΔY/Y от dE для четырёх направлений."""
    centers = sorted(table.center.unique())
    fig, axes = plt.subplots(1, len(centers), figsize=(6.5 * len(centers), 5),
                             squeeze=False, layout="constrained")
    for ax, center in zip(axes[0], centers):
        part = table[table.center == center]
        recordings = sorted(part.recording.unique())
        ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
        for direction in DIRECTIONS:
            rows = part[part.direction == direction]
            color = DIRECTION_COLORS[direction]
            by_recording = [rows[rows.recording == r].sort_values("nominal_dE") for r in recordings]
            if len(recordings) > 1 and not all(
                    np.allclose(r.luminance_change_pct, by_recording[0].luminance_change_pct)
                    for r in by_recording):
                for r in by_recording:
                    ax.plot(r.dE, r.luminance_change_pct, color=color, alpha=0.3, linewidth=1)
            mean = rows.groupby("nominal_dE")[["dE", "luminance_change_pct"]].mean()
            ax.plot(mean.dE, mean.luminance_change_pct, color=color, linewidth=2.2,
                    marker="o", markersize=7, markerfacecolor="white", markeredgewidth=2,
                    label=direction, zorder=3)
        ax.set_title(f"Центр {center} · записей: {len(recordings)}", loc="left")
        ax.set_xlabel(CONTRAST_LABEL)
        ax.set_ylabel("Изменение яркости (Y_test − Y_center) / Y_center, %")
        ax.grid(True, linewidth=0.6, color="#DDDDDD")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(title="Направление", frameon=False)
    fig.suptitle("Изменение яркости тестового стимула относительно центра", fontweight="bold")
    return fig
