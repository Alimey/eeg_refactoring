"""Средние условия и отдельная таблица r, ρ и STRESS на одном рисунке."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from stress_analysis import settings as cfg


def plot_metrics(means, metrics, column, xlabel, ylabel, title):
    fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(14, 7),
                                      gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
    for (center, direction), part in means.groupby(["center", "direction"]):
        ax.errorbar(part[column], part.distance, yerr=part["sem"],
                    fmt=cfg.CENTER_MARKERS.get(center, "o"), markersize=6, capsize=2,
                    color=cfg.DIRECTION_COLORS[direction], linestyle="none",
                    label=f"Центр {center}, {direction}", alpha=.8)
    overall = metrics[metrics.scope == "all"].iloc[0]
    if np.isfinite(overall.slope):
        x = np.array([means[column].min(), means[column].max()])
        ax.plot(x, overall.slope * x + overall.intercept, "--", color="0.3", lw=1.3,
                label="Линейная регрессия (со сдвигом)")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best", ncol=2)
    table_ax.axis("off")
    rows = []
    for row in metrics.itertuples():
        label = "Все условия" if row.scope == "all" else row.scope.replace("center", "Центр")
        values = [row.pearson_r, row.spearman_rho, row.stress]
        rows.append([label, str(row.n_points)] +
                    [f"{value:.1f}" if i == 2 else f"{value:+.2f}" for i, value in enumerate(values)])
        rows[-1] = ["—" if text == "nan" or text == "+nan" else text for text in rows[-1]]
        if row.stress_status == "negative_scale":
            rows[-1][-1] += "*"
    table = table_ax.table(cellText=rows, colLabels=["Условия", "N", "Пирсон r", "Спирмен ρ", "STRESS"],
                           colWidths=[.35, .08, .18, .21, .18], cellLoc="center", bbox=[0, .22, 1, .65])
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("0.85")
        cell.set_linewidth(.5)
        if row == 0:
            cell.set_facecolor("0.96")
    table_ax.text(0, .15, "STRESS: 0–100; масштаб без сдвига.\n"
                         "* Масштаб F < 0: обратный знак ответа.\n"
                         "Точки: среднее по людям ± SEM.\n"
                         "N — число условий; причины пропусков — в CSV.",
                  transform=table_ax.transAxes, va="top", fontsize=9, linespacing=1.5)
    fig.suptitle(title, fontsize=13)
    return fig
