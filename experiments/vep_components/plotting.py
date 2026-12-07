"""Индивидуальные VEP, групповые окна и топографии кандидатов."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from vep_components import settings as cfg


VIEW_TITLES = {"all": "Все направления", "+a": "+a′", "-a": "−a′", "+b": "+b′", "-b": "−b′"}
TRANSITION_TITLES = {
    "both": "центр ↔ стимул",
    "to_test": "центр → стимул",
    "to_reference": "стимул → центр",
}


def plot_waveforms(views, analyses, times, roi_indices, names, center, transition, folder):
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(names)))
    for subject_index in (None, *range(len(names))):
        fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, layout="constrained")
        for ax, view in zip(axes.flat, VIEW_TITLES):
            ax.set_title(VIEW_TITLES[view], loc="left", fontsize=11)
            ax.axhline(0, color="0.75", lw=0.6)
            ax.axvline(0, color="0.6", lw=0.8)
            ax.axvspan(500, 780, color="0.5", alpha=0.06)
            ax.grid(alpha=0.15)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-200, 780)
            if view not in views:
                ax.text(0.5, 0.5, "Нет общих условий", transform=ax.transAxes, ha="center")
                continue
            roi = views[view][:, roi_indices].mean(axis=1)
            windows, peaks, _, _ = analyses[view]
            if subject_index is None:
                for name, wave, color in zip(names, roi, colors):
                    ax.plot(times, wave, color=color, alpha=0.6, lw=0.9, label=name)
                ax.plot(times, roi.mean(axis=0), color="black", lw=1.8, label="Среднее по людям")
            else:
                ax.plot(times, roi[subject_index], color=colors[subject_index], lw=1.3)
                found = peaks[(peaks.subject == names[subject_index]) & peaks.detected]
                for _, peak in found.iterrows():
                    index = np.argmin(abs(times - peak.latency_ms))
                    ax.scatter(times[index], roi[subject_index, index], s=20, color="black", zorder=4)
            for i, window in enumerate(windows):
                ax.axvspan(window["start_ms"], window["end_ms"], color="C0" if window["polarity"] > 0 else "C3", alpha=0.08)
                ax.text(window["template_ms"], 0.98 if i % 2 == 0 else 0.88,
                        window["component"], transform=ax.get_xaxis_transform(),
                        va="top", ha="center", fontsize=8)
            ax.margins(y=0.25)
        axes[2, 1].axis("off")
        if subject_index is None:
            handles, labels = [], []
            for ax in axes.flat:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    break
            axes[2, 1].legend(handles, labels, loc="upper left", frameon=False, fontsize=9)
            axes[2, 1].text(0, 0.04, "Тонкие линии — испытуемые; чёрная — среднее.\n"
                                   "Цветные окна — кандидаты; серый фон — 500–780 мс.",
                            transform=axes[2, 1].transAxes, fontsize=9)
            title, filename = "Индивидуальные и групповой VEP", "overview.png"
        else:
            axes[2, 1].text(0, 0.8, "Точки — найденные локальные пики.\n"
                                   "Цветные окна — кандидаты по групповому VEP.\n"
                                   "Серый фон — отдельный поздний интервал.",
                            transform=axes[2, 1].transAxes, fontsize=10)
            title, filename = f"Испытуемый от {names[subject_index]}", f"subject_{names[subject_index]}.png"
        fig.suptitle(f"{title} · центр {center}\n{TRANSITION_TITLES[transition]}", fontsize=14)
        fig.supxlabel("Время после смены цвета, мс")
        fig.supylabel("Средняя амплитуда ROI, мкВ")
        fig.savefig(folder / filename, dpi=180)
        plt.close(fig)


def plot_topographies(maps, peaks, info, names, center, transition, view, folder):
    for component, values in maps.items():
        finite = np.isfinite(values).all(axis=1)
        limit = float(np.max(abs(values[finite]))) if finite.any() else 1.0
        limit = max(limit, 0.01)
        ncols = min(4, len(names))
        nrows = int(np.ceil(len(names) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.1 * nrows),
                                 squeeze=False, layout="constrained")
        image = None
        for i, (ax, name) in enumerate(zip(axes.flat, names)):
            ax.set_title(f"Испытуемый от\n{name}", fontsize=10)
            if finite[i]:
                image, _ = mne.viz.plot_topomap(values[i], info, axes=ax, show=False,
                                               vlim=(-limit, limit), cmap="RdBu_r", contours=0)
                row = peaks[(peaks.subject == name) & (peaks.component == component)].iloc[0]
                ax.text(0.5, -0.08, f"{row.latency_ms:.0f} мс", transform=ax.transAxes, ha="center")
            else:
                ax.text(0.5, 0.5, "Пик не найден", transform=ax.transAxes, ha="center")
                ax.axis("off")
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        if image is not None:
            fig.colorbar(image, ax=list(axes.flat), shrink=0.65, label="мкВ")
        fig.suptitle(f"{component} · центр {center} · {VIEW_TITLES[view]}\n"
                     f"{TRANSITION_TITLES[transition]} · среднее ±{cfg.AMPLITUDE_HALF_MS} мс около индивидуального пика", fontsize=12)
        fig.savefig(folder / f"topography_{view}_{component}.png", dpi=180)
        plt.close(fig)
