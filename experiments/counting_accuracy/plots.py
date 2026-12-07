"""Точность ответов по записям и ошибки отдельных подсчётов."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_subject(table, recording, center):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    valid = table[table.status == "ok"]
    axes[0].plot(valid.answer_number, valid.correct_answer, "o-", ms=3, lw=1, label="Правильное число")
    axes[0].plot(valid.answer_number, valid.participant_answer, "o-", ms=3, lw=1, label="Ответ испытуемого")
    axes[0].set_ylabel("Число стимулов")
    axes[0].legend(frameon=False)
    relative = valid[valid.relative_error_pct.notna()]
    axes[1].bar(relative.answer_number, relative.relative_error_pct, color="#537FA8", width=.7)
    axes[1].axhline(0, color="0.4", lw=.8)
    axes[1].set_ylabel("Ошибка подсчёта, %")
    axes[2].plot(table.answer_number, table.count_score, "o-", color="#33856B", ms=3, lw=1)
    axes[2].set(xlabel="Номер подсчёта", ylabel="Близость ответа, k", ylim=(-.05, 1.05))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    invalid = int((table.status != "ok").sum())
    fig.suptitle(f"Испытуемый от {recording} · центр {center}" +
                 (f" · неполных/некорректных ответов: {invalid}" if invalid else ""))
    return fig


def plot_error_distribution(table, recording, center):
    values = table.relative_error_pct.dropna().to_numpy(float)
    fig, (hist, box) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    if len(values):
        hist.hist(values, bins=min(15, max(5, int(np.sqrt(len(values))))),
                  color="#537FA8", edgecolor="white", alpha=.85)
        hist.axvline(np.median(values), color="#C97824", lw=1.5, linestyle="--", label="Медиана")
        box.boxplot(values, vert=False, widths=.35, whis=(5, 95), showfliers=False,
                    patch_artist=True, boxprops={"facecolor": "#D6E3ED", "edgecolor": "#537FA8"},
                    medianprops={"color": "#C97824", "linewidth": 1.5})
        offsets = np.random.default_rng(0).uniform(-.1, .1, len(values))
        box.scatter(values, 1 + offsets, s=16, alpha=.65, color="#315E85", zorder=3)
    else:
        hist.text(.5, .5, "Нет ответов с определённой процентной ошибкой",
                  transform=hist.transAxes, ha="center", va="center")
    for ax in (hist, box):
        ax.axvline(0, color="0.35", linewidth=1, label="Точный ответ")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
    hist.set_ylabel("Число подсчётов")
    hist.yaxis.set_major_locator(MaxNLocator(integer=True))
    hist.legend(frameon=False, fontsize=9)
    box.set(yticks=[], ylim=(.65, 1.35), xlabel="Ошибка подсчёта, % (− недосчёт; + пересчёт)")
    box.set_title("Точки — ответы; ящик — 25–75%; усы — 5–95% распределения", fontsize=9)
    fig.suptitle(f"Испытуемый от {recording} · центр {center}\n"
                 f"Ошибка ответов: показано {len(values)} из {len(table)} подсчётов", fontsize=12)
    return fig


def plot_summary(summary, center):
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, .55 * len(summary) + 1.5)),
                             sharey=True, layout="constrained")
    y = np.arange(len(summary))
    for pos, row in zip(y, summary.itertuples()):
        for ax, value, text, color in zip(
                axes, [row.trust_coefficient, row.exact_accuracy],
                [f"{row.trust_coefficient:.3f}", f"{row.n_correct}/{row.n_scored} ({100 * row.exact_accuracy:.1f}%)"],
                ["#33856B", "#537FA8"]):
            if np.isfinite(value):
                ax.barh(pos, value, height=.6, color=color)
                ax.text(value + .015, pos, text, va="center", fontsize=9)
            else:
                ax.text(.015, pos, "Нет данных для оценки", va="center", fontsize=9)
    axes[0].set(yticks=y, yticklabels=summary.recording)
    axes[0].invert_yaxis()
    for ax, label in zip(axes, ["Коэффициент близости подсчётов, K", "Доля точных подсчётов"]):
        ax.set(xlim=(0, 1.35), xticks=np.arange(0, 1.01, .2), xlabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"Точность подсчёта стимулов · центр {center}")
    return fig
