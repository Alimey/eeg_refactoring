"""Кривые человек–остальные и средний межнаблюдательский STRESS."""

import matplotlib.pyplot as plt
import numpy as np


def format_axes(ax, title, upper):
    ax.set(title=title, xlabel='Суммарное время предъявлений на цветовую пару на человека, с',
           ylabel='Межнаблюдательский STRESS', ylim=(0, min(102, max(10, upper * 1.1)) if np.isfinite(upper) else 100))
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)


def plot_group(group, individual, title):
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    for recording, rows in individual.groupby('recording', sort=False):
        rows = rows.sort_values('n')
        ax.plot(rows.group_time_per_pair_s, rows.stress_median, lw=.9, alpha=.6, label=recording)
    group = group.sort_values('n')
    ax.fill_between(group.time_per_pair_s, group.stress_q05, group.stress_q95, color='#E58A23', alpha=.18)
    ax.plot(group.time_per_pair_s, group.stress_median, 'o-', lw=2.4, ms=4, color='#D97714',
            label='Средний STRESS группы')
    negative = group[group.negative_scale_repeats > 0]
    if len(negative):
        ax.scatter(negative.time_per_pair_s, negative.stress_median, marker='x', color='#AA2525', zorder=4,
                   label='Есть повторы с F < 0')
    format_axes(ax, title, max(group.stress_q95.max(), individual.stress_median.max()))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='best')
    fig.supxlabel('Тонкие линии: человек против остальных. Оранжевая: медиана среднего STRESS по людям.\n'
                  'Полоса: 5–95-й процентили случайных наборов эпох; паузы на ответы не включены.', fontsize=9)
    return fig


def plot_individual(rows, title):
    rows = rows.sort_values('n')
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    ax.fill_between(rows.time_per_pair_s, rows.stress_q05, rows.stress_q95, color='#E58A23', alpha=.18)
    ax.plot(rows.time_per_pair_s, rows.stress_median, 'o-', color='#D97714', ms=4)
    negative = rows[rows.negative_scale_repeats > 0]
    if len(negative):
        ax.scatter(negative.time_per_pair_s, negative.stress_median, marker='x', color='#AA2525', label='F < 0')
        ax.legend(frameon=False)
    format_axes(ax, title, rows.stress_q95.max())
    fig.supxlabel('Эталон: среднее остальных людей того же центра при том же N.\n'
                  'Линия: медиана; полоса: 5–95-й процентили случайных наборов эпох.', fontsize=9)
    return fig
