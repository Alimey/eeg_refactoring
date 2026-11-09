"""Точность ответов по записям и ошибки отдельных подсчётов."""

import matplotlib.pyplot as plt
import numpy as np


def plot_subject(table, recording, center):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    valid = table[table.status == "ok"]
    axes[0].plot(valid.answer_number, valid.correct_answer, "o-", ms=3, lw=1, label="Правильное число")
    axes[0].plot(valid.answer_number, valid.participant_answer, "o-", ms=3, lw=1, label="Ответ испытуемого")
    axes[0].set_ylabel("Число стимулов")
    axes[0].legend(frameon=False)
    axes[1].bar(valid.answer_number, valid.error, color="#537FA8", width=.7)
    axes[1].axhline(0, color="0.4", lw=.8)
    axes[1].set_ylabel("Ответ − правильное число")
    axes[2].plot(table.answer_number, table.count_score, "o-", color="#33856B", ms=3, lw=1)
    axes[2].set(xlabel="Номер подсчёта", ylabel="Близость ответа, k", ylim=(-.05, 1.05))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    invalid = int((table.status != "ok").sum())
    fig.suptitle(f"Испытуемый от {recording} · центр {center}" +
                 (f" · неполных/некорректных ответов: {invalid}" if invalid else ""))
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
