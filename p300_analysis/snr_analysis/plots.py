"""Индивидуальный и групповой SNR: четыре направления, цвет по dE."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from config import CONTRASTS, DIRECTIONS
from snr_analysis.analysis import METHOD


def plot_snr(summary, folder, settings, group=False):
    if "method" not in summary or set(summary.method) != {METHOD}:
        raise ValueError("Таблица рассчитана старым методом SNR. Запустите анализ без --plots-only")
    if summary.empty:
        raise ValueError("В таблице нет оценок SNR")
    if group and ("scope" not in summary or set(summary.scope) != {"group_erp"}):
        raise ValueError("Нужна таблица SNR группового ERP, рассчитанного из эпох")
    colors = dict(zip(CONTRASTS, plt.get_cmap("viridis")(np.linspace(.1, .85, len(CONTRASTS)))))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.88, hspace=.32, wspace=.2)
    first = summary.iloc[0]
    title = (f"Group ERP — center {int(first.center)} — {int(first.n_subjects)} participants"
             if group else f"Испытуемый от {first.recording} — center {int(first.center)}")
    fig.suptitle(title, fontsize=13)
    plotted_ns = set()
    for index, (axis, direction) in enumerate(zip(axes.flat, DIRECTIONS)):
        for nominal, cell in summary[summary.direction == direction].groupby("dE_nominal"):
            cell = cell[cell.n.isin(settings.n_values)].sort_values("n")
            if cell.empty:
                continue
            plotted_ns.update(cell.n)
            axis.plot(cell.n, cell.snr_db_median, "o-", ms=4, lw=1.5, color=colors[nominal])
            axis.fill_between(cell.n.to_numpy(), cell.snr_db_q05.to_numpy(),
                              cell.snr_db_q95.to_numpy(), color=colors[nominal], alpha=.1)
        axis.set_title(f"Direction {direction}", loc="left", fontsize=11)
        axis.grid(axis="y", linewidth=.6, alpha=.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
        if index % 2 == 0:
            axis.set_ylabel("SNR (dB)")
        if index >= 2:
            axis.set_xlabel("Epochs per participant per condition" if group else "Averaged epochs per condition")
    if plotted_ns:
        axes[0, 0].set_xticks(sorted(plotted_ns))
    handles = [Line2D([], [], color=colors[nominal], lw=2,
                      label=f"ΔE = {cell.dE.mean():.1f}")
               for nominal, cell in summary.groupby("dE_nominal")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=5, frameon=False, fontsize=9)
    fig.text(.5, .075, "Shading: 5–95% of random subsets", ha="center", fontsize=8, color="#666")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("group_snr_by_direction.png" if group else "snr_by_direction.png")
    fig.savefig(path, dpi=settings.dpi)
    plt.close(fig)
    return path
