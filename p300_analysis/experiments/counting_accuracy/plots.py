"""Точность ответов по записям и ошибки отдельных подсчётов."""

import matplotlib.pyplot as plt
import numpy as np


def plot_subject(table, recording, center):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    valid = table[table.status == "ok"]
    axes[0].plot(valid.answer_number, valid.correct_answer, "o-", ms=3, lw=1, label="Правильное число")
    axes[0].plot(valid.answer_number, valid.participant_answer, "o-", ms=3, lw=1, label="Ответ испытуемого")
    axes[0].set_ylabel("Число стимулов")
    axes[0].legend(frameon=False)
    axes[1].bar(valid.answer_number, valid.error, color="#537FA8", width=.7)
    axes[1].axhline(0, color="0.4", lw=.8)
    axes[1].set(xlabel="Номер подсчёта", ylabel="Ответ − правильное число")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    invalid = int((table.status != "ok").sum())
    fig.suptitle(f"Испытуемый от {recording} · центр {center}" +
                 (f" · неполных/некорректных ответов: {invalid}" if invalid else ""))
    return fig


def plot_summary(summary, center):
    fig, ax = plt.subplots(figsize=(9, max(3, .55 * len(summary) + 1.5)), layout="constrained")
    y = np.arange(len(summary))
    for pos, row in zip(y, summary.itertuples()):
        if np.isfinite(row.trust_coefficient):
            ax.barh(pos, row.trust_coefficient, height=.6, color="#537FA8")
            ax.text(row.trust_coefficient + .015, pos,
                    f"{row.n_correct}/{row.n_scored} ({100 * row.trust_coefficient:.1f}%)", va="center", fontsize=9)
        else:
            ax.text(.015, pos, "Нет данных для оценки", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=summary.recording, xlim=(0, 1.25), xticks=np.arange(0, 1.01, .2),
           xlabel="Доля точных подсчётов", title=f"Точность подсчёта стимулов · центр {center}")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    return fig
