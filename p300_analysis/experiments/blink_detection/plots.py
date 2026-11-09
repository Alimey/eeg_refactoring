"""Обзор морганий по записи: огибающая лобного сигнала, амплитуды, доля эпох по условиям."""

import matplotlib.pyplot as plt
import numpy as np

from config import CONTRASTS, DIRECTIONS


def envelope(signal, sfreq, max_bins=4000):
    """Минимум и максимум по коротким интервалам — лёгкая и точная картинка длинной записи."""
    size = max(1, int(np.ceil(len(signal) / max_bins)))
    usable = len(signal) // size * size
    blocks = signal[:usable].reshape(-1, size)
    times = (np.arange(len(blocks)) * size + size / 2) / sfreq / 60
    return times, blocks.min(axis=1), blocks.max(axis=1)


def plot_overview(label, detection, sfreq, epochs_table):
    both = detection["polarity"] == "both"
    oriented = detection["filtered"] * (1 if both else detection["polarity"])
    oriented = oriented - np.median(oriented)
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.1, 1))
    ax = fig.add_subplot(grid[0, :])
    times, low, high = envelope(oriented, sfreq)
    ax.fill_between(times, low, high, color="#555555", linewidth=0)
    peaks = detection["samples"]
    for sign, threshold in detection["thresholds_uv"].items():
        color = "#C0392B" if sign > 0 else "#2471A3"
        plotted_sign = sign if both else 1
        ax.axhline(plotted_sign * threshold, color=color, linewidth=1, linestyle="--",
                   label=f"Порог {sign:+.0f}: {threshold:.0f} мкВ")
        selected = peaks[detection["polarities"] == sign]
        ax.plot(selected / sfreq / 60, oriented[selected], "v" if plotted_sign > 0 else "^",
                color=color, markersize=4, label=f"Пики {sign:+.0f}: {len(selected)}")
    ax.set_xlabel("Время записи, мин")
    ax.set_ylabel("Лобный сигнал, мкВ")
    sign_text = "обе полярности" if both else f"знак {detection['polarity']:+.0f}"
    ax.set_title(f"{label}: лобный сигнал {detection['band']} Гц, {sign_text}",
                 loc="left")
    ax.legend(frameon=False, loc="upper right")

    ax = fig.add_subplot(grid[1, 0])
    if len(peaks):
        ax.hist(detection["amplitudes_uv"], bins=30, color="#7F8C8D")
    for sign, threshold in detection["thresholds_uv"].items():
        ax.axvline(threshold, color="#C0392B" if sign > 0 else "#2471A3", linestyle="--")
    ax.set_xlabel("Модуль амплитуды моргания, мкВ")
    ax.set_ylabel("Число")
    ax.set_title("Амплитуды найденных морганий", loc="left")

    ax = fig.add_subplot(grid[1, 1])
    share = np.full((len(DIRECTIONS), len(CONTRASTS)), np.nan)
    for i, direction in enumerate(DIRECTIONS):
        for j, nominal in enumerate(CONTRASTS):
            part = epochs_table[(epochs_table.direction == direction) & (epochs_table.dE == nominal)]
            if len(part):
                share[i, j] = 100 * part.blink_analysis_window.mean()
    image = ax.imshow(share, cmap="Reds", vmin=0, vmax=max(10, np.nanmax(share) if np.isfinite(share).any() else 10),
                      aspect="auto")
    for i in range(len(DIRECTIONS)):
        for j in range(len(CONTRASTS)):
            if np.isfinite(share[i, j]):
                ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(CONTRASTS)), [str(c) for c in CONTRASTS])
    ax.set_yticks(range(len(DIRECTIONS)), DIRECTIONS)
    ax.set_xlabel("Исходная метка dE")
    ax.set_title("% эпох с морганием в окне −200…300 мс", loc="left")
    fig.colorbar(image, ax=ax, label="%")
    return fig
