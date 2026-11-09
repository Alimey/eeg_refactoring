"""STRESS по группе и по направлениям от среднего времени на цветовую пару."""

import matplotlib.pyplot as plt
import numpy as np


def plot_curves(table, title):
    scopes = list(dict.fromkeys(table.scope))
    panels = len(scopes)
    upper = table.stress_q95.max()
    ymax = min(102, max(10, upper * 1.1)) if np.isfinite(upper) else 100
    fig, axes = plt.subplots(1 if panels == 1 else 3, 1 if panels == 1 else 2,
                             figsize=(8, 5) if panels == 1 else (12, 10), squeeze=False,
                             layout="constrained")
    for ax, scope in zip(axes.flat, scopes):
        part = table[table.scope == scope].sort_values('time_per_pair_s')
        valid = part[part.valid_repeats > 0]
        ax.plot(valid.time_per_pair_s, valid.stress_median, 'o-', color='#537FA8', ms=4)
        ax.fill_between(valid.time_per_pair_s, valid.stress_q05, valid.stress_q95, color='#537FA8', alpha=.18)
        flagged = valid[valid.negative_scale_repeats > 0]
        if len(flagged):
            ax.scatter(flagged.time_per_pair_s, flagged.stress_median, marker='x', color='#BA452D', zorder=4,
                       label='Есть повторы с F < 0')
            ax.legend(frameon=False, fontsize=8)
        if not len(valid):
            ax.text(.5, .5, 'Нет определённого STRESS', transform=ax.transAxes, ha='center')
        ax.set(title='Все условия' if scope == 'all' or len(scope.split()) == 2 else f'Направление {scope.split()[-1]}',
               ylabel='STRESS', ylim=(0, ymax))
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in list(axes.flat)[panels:]:
        ax.set_visible(False)
    fig.suptitle(title + '\nЛиния — медиана; полоса — 5–95-й процентили случайных наборов эпох', fontsize=12)
    fig.supxlabel('Среднее время на цветовую пару на человека, с', fontsize=11)
    return fig
