"""Индивидуальный и групповой SNR: четыре направления, цвет по dE."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from config import CONTRASTS, DIRECTIONS
from analysis_scope import transition_title
from epoch_count_analysis.analysis import METHOD
from epoch_count_analysis.correlations import CORRELATION_METHOD, FIELDS
from epoch_count_analysis.sampling import EPOCH_POLICY, requested_grid
from epoch_count_analysis.losses import LOSS_METHOD


def epoch_ticks(values, settings):
    values = sorted(set(values))
    if not values:
        return []
    regular = sorted(set(settings.n_values))
    ticks = [n for n in regular if values[0] <= n <= values[-1]]
    if values[-1] not in ticks:
        spacing = min(np.diff(regular)) / 2 if len(regular) > 1 else 0
        if ticks and values[-1] - ticks[-1] < spacing:
            ticks.pop()
        ticks.append(values[-1])
    return ticks


def _requested_rows(cell, settings):
    grid = requested_grid([int(cell.n.max())] if not cell.empty else [], settings)
    return cell[cell.n.isin(grid)].sort_values('n')


def plot_snr(summary, folder, settings, group=False):
    if "method" not in summary or set(summary.method) != {METHOD}:
        raise ValueError("Таблица рассчитана старым методом SNR. Запустите анализ без --plots-only")
    if 'epoch_policy' not in summary or set(summary.epoch_policy) != {EPOCH_POLICY}:
        raise ValueError('Изменилась логика отбора эпох. Запустите анализ без --plots-only')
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
    fig.suptitle(f"{title}\n{transition_title()}", fontsize=13)
    plotted_ns = set()
    for index, (axis, direction) in enumerate(zip(axes.flat, DIRECTIONS)):
        for nominal, cell in summary[summary.direction == direction].groupby("dE_nominal"):
            cell = _requested_rows(cell, settings)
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
            axis.set_xlabel("Requested epochs per participant per condition" if group
                            else "Requested epochs per condition")
    if plotted_ns:
        axes[0, 0].set_xticks(epoch_ticks(plotted_ns, settings))
    handles = [Line2D([], [], color=colors[nominal], lw=2,
                      label=f"ΔE = {cell.dE.mean():.1f}")
               for nominal, cell in summary.groupby("dE_nominal")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=5, frameon=False, fontsize=9)
    fig.text(.5, .075, "Shading: 5–95% of random subsets\nUsed epochs: min(N, available)",
             ha="center", fontsize=8, color="#666")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("group_snr_by_direction.png" if group else "snr_by_direction.png")
    fig.savefig(path, dpi=settings.dpi)
    plt.close(fig)
    return path


def plot_correlations(summary, folder, settings, loss=False):
    method = LOSS_METHOD if loss else CORRELATION_METHOD
    if summary.empty or 'method' not in summary or set(summary.method) != {method}:
        raise ValueError('Нужна таблица корреляций: запустите анализ без --plots-only')
    titles = {'amp': 'P100 amplitude', 'neg_amp': 'N145 amplitude'}
    curves = [('pearson', 'Pearson r', '#31688e'), ('spearman', 'Spearman ρ', '#8754a2')]
    first = summary.iloc[0]
    reference_n = int(first.reference_n) if loss else None
    loss_labels = {'absolute_difference': f'Absolute deviation from N = {reference_n}',
                   'strength_loss': f'Loss of correlation strength vs N = {reference_n}',
                   'relative_strength_loss': f'Loss of correlation strength vs N = {reference_n} (%)'}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for field in FIELDS:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), sharex=True, sharey=not loss)
        fig.subplots_adjust(left=.08, right=.98, bottom=.13, top=.86, hspace=.3, wspace=.15)
        for index, (axis, direction) in enumerate(zip(axes.flat, [*DIRECTIONS, 'all'])):
            cell = summary[(summary.field == field) & (summary.direction == direction)]
            cell = _requested_rows(cell, settings)
            for name, _, color in curves:
                axis.plot(cell.n, cell[f'{name}_loss' if loss else f'{name}_median'],
                          color=color, ms=3.5, lw=1.5,
                          marker='o' if name == 'pearson' else 's',
                          linestyle='-' if name == 'pearson' else '--')
                if not loss:
                    axis.fill_between(cell.n.to_numpy(), cell[f'{name}_q05'].to_numpy(),
                                      cell[f'{name}_q95'].to_numpy(), color=color, alpha=.12)
            if loss and cell[['pearson_loss', 'spearman_loss']].isna().all().all():
                missing = cell[['pearson_loss_status', 'spearman_loss_status']].eq('missing_reference').any().any()
                message = f'No estimate at N = {reference_n}' if missing else 'Loss undefined for this reference'
                axis.text(.5, .5, message, transform=axis.transAxes, ha='center', va='center',
                          fontsize=9, color='#777777',
                          bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 3})
            axis.set_title('All directions pooled' if direction == 'all' else f'Direction {direction}',
                           loc='left', fontsize=11)
            axis.axhline(0, lw=.7, color='#999999', zorder=0)
            axis.grid(axis='y', linewidth=.6, alpha=.25)
            axis.spines[['top', 'right']].set_visible(False)
            axis.tick_params(labelsize=9, labelbottom=index >= 3 or index == 2)
            if not loss:
                axis.set_ylim(-1.05, 1.05)
            axis.set_xticks(epoch_ticks(cell.n, settings))
        if loss and first.loss_kind == 'absolute_difference':
            for axis in list(axes.flat)[:-1]:
                axis.set_ylim(bottom=0)
        legend = axes.flat[-1]
        legend.axis('off')
        legend.legend(handles=[Line2D([], [], color=color, lw=1.5, label=label,
                                      marker='o' if name == 'pearson' else 's',
                                      linestyle='-' if name == 'pearson' else '--')
                               for name, label, color in curves], loc='upper left', frameon=False,
                      bbox_to_anchor=(.05, .85))
        note = (f'Reference: N = {reference_n}\nLoss calculated from median\ncorrelation coefficients\nUsed: min(N, available epochs)\nPanel-specific y scales'
                if loss else 'Line: median\nShading: 5th–95th percentiles\nof random epoch subsets\nUsed: min(N, available epochs)')
        legend.text(.08, .58, note,
                    transform=legend.transAxes, va='top', fontsize=9, color='#666666', linespacing=1.6)
        title = f'{titles[field]} — center {int(first.center)} — {int(first.n_subjects)} participants'
        fig.suptitle((f'{title} — loss vs N = {reference_n}' if loss else title) + f'\n{transition_title()}',
                     fontsize=13)
        fig.supxlabel('Requested epochs per participant per condition', fontsize=11, y=.035)
        fig.supylabel(loss_labels[first.loss_kind] if loss else 'Correlation coefficient', fontsize=11, x=.015)
        prefix = 'correlation_loss' if loss else 'correlation'
        path = folder / f'{prefix}_{field}_by_epochs.png'
        fig.savefig(path, dpi=settings.dpi)
        plt.close(fig)
        paths.append(path)
    return paths
