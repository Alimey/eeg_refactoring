"""Групповые графики, диагностика окон и топографии xDAWN."""

from pathlib import Path
import mne
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import matplotlib.patheffects as pe
from scipy import stats
from group_analysis import subject_contrast, subject_value, with_contrast_axis
from component_selection import remove_latency_figures
from analysis_scope import result_directory, transition_title
from config import (
    AMP_COLOR,
    AMP_NORM,
    CONTRASTS,
    CONTRAST_AXES,
    CONTRAST_LABEL,
    DIRECTIONS,
    FIG_NAMES,
    NEG_COLOR,
    NEG_TEMPLATE_END,
    P100_TEMPLATE_WINDOW,
    POSTER_FONT_SCALE,
    POSTER_LINE_SCALE,
    POSTER_MODE,
    SAVE_DIR,
    SAVE_DPI,
    SAVE_FIG,
    SHOW_FIT_LINE,
    SHOW_SUBJECT_LINES,
    SUBJECTS,
    SUBJECT_CMAP,
    SUBJECT_LINE_ALPHA,
    TOPO_MAX_COLS,
    TOPO_SPHERE,
)


def apply_plot_style():
    """Настраивает экранный или постерный стиль графиков."""
    scale = POSTER_FONT_SCALE if POSTER_MODE else 1.0
    style = {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#C7C7C7",
        "axes.labelcolor": "#444444",
        "axes.labelsize": 10 * scale,
        "axes.titlesize": 11 * scale,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "xtick.labelsize": 9 * scale,
        "ytick.labelsize": 9 * scale,
        "legend.fontsize": 9 * scale,
        "font.family": "DejaVu Sans",
    }
    if POSTER_MODE:
        style.update({
            "axes.linewidth": POSTER_LINE_SCALE,
            "xtick.major.width": POSTER_LINE_SCALE,
            "ytick.major.width": POSTER_LINE_SCALE,
        })
    plt.rcParams.update(style)


def topomap_picks(info):
    """Возвращает индексы каналов с конечными ненулевыми координатами."""
    picks = []
    for idx, ch in enumerate(info["chs"]):
        loc = ch["loc"][:3]
        if np.all(np.isfinite(loc)) and not np.allclose(loc, 0.0):
            picks.append(idx)
    return picks


def head_radius(info, margin=1.03):
    """Вычисляет радиус головы по проекции электродов на плоскость топографии."""
    loc = np.array([ch["loc"][:3] for ch in info["chs"]])
    r = np.linalg.norm(loc, axis=1)
    pol = np.arccos(np.clip(loc[:, 2] / r, -1.0, 1.0))
    return float(np.max(pol * r / (np.pi / 2.0)) * margin)


def clip_to_head(ax, im, cn, sphere):
    """Ограничивает интерполяцию и изолинии окружностью головы."""
    if isinstance(sphere, str):
        return

    arr = np.asarray(sphere, dtype=float).ravel()
    radius = float(arr[-1])
    origin = (float(arr[0]), float(arr[1])) if arr.size == 4 else (0.0, 0.0)

    clip = plt.Circle(origin, radius, transform=ax.transData)
    im.set_clip_path(clip)

    if cn is not None:
        try:
            cn.set_clip_path(clip)
        except AttributeError:
            for coll in cn.collections:
                coll.set_clip_path(clip)


def figure_path(key, n_subjects, suffix=""):
    """Путь графика в подпапке центра, выбранного в SUBJECTS; suffix — перед расширением."""
    fields = {"n": n_subjects, "norm": AMP_NORM}
    centers = {center for center, _ in SUBJECTS}
    folder = f"{next(iter(centers))}_center" if len(centers) == 1 else "combined_centers"
    name = Path(FIG_NAMES[key].format(**fields))
    return result_directory(SAVE_DIR.format(**fields), folder) / f"{name.stem}{suffix}{name.suffix}"


def save_figure(fig, key, n_subjects, tight=True, suffix=""):
    """Сохраняет фигуру, создавая папку при необходимости."""
    if not SAVE_FIG:
        return
    path = figure_path(key, n_subjects, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches=bbox)
    print(f"сохранено: {path}")


def fit_and_annotate(ax, points_x, points_y, label, title_prefix=None):
    """Строит линейную регрессию и выводит коэффициенты корреляции."""
    if len(points_x) < 3 or len(np.unique(points_x)) < 2:
        return None

    x = np.asarray(points_x, dtype=float)
    y = np.asarray(points_y, dtype=float)
    if np.ptp(y) == 0:
        return None

    # Описательная регрессия: повторные измерения не являются независимыми.
    fit = stats.linregress(x, y)
    rho, rho_p = stats.spearmanr(x, y)

    padding = 0.05 * np.ptp(x)
    x_line = np.array([np.min(x) - padding, np.max(x) + padding])
    ax.plot(
        x_line, fit.slope * x_line + fit.intercept,
        linewidth=(1.2 * POSTER_LINE_SCALE if POSTER_MODE else 1.2),
        linestyle="--", color="#333333", alpha=0.85, zorder=4,
    )

    if POSTER_MODE:
        stat_line = (
            f"Pearson r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g})\n"
            f"Spearman ρ = {rho:+.2f} (p = {rho_p:.3g})"
        )
        annotation = stat_line
        annotation_fontsize = 7 * POSTER_FONT_SCALE
    else:
        annotation = (
            f"y = {fit.slope:+.4g}·x {fit.intercept:+.4g}\n"
            f"Pearson r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g}), R² = {fit.rvalue ** 2:.2f}\n"
            f"Spearman ρ = {rho:+.2f} (p = {rho_p:.3g})"
        )
        annotation_fontsize = 8

    if title_prefix:
        annotation = f"{title_prefix}\n{annotation}"

    if POSTER_MODE:
        text_color = "#444444"
        bbox_style = dict(boxstyle="round,pad=0.4", facecolor="#FAFAFA",
                          edgecolor="#DDDDDD", linewidth=0.7, alpha=0.95)
        font_weight = "normal"
    else:
        text_color = "#444444"
        bbox_style = dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#DDDDDD", alpha=0.85)
        font_weight = "normal"

    ax.annotate(
        annotation,
        xy=(0.02, 1.0), xycoords="axes fraction",
        xytext=(0, 10 * (POSTER_FONT_SCALE if POSTER_MODE else 1.0)),
        textcoords="offset points",
        ha="left", va="bottom",
        fontsize=annotation_fontsize, color=text_color, linespacing=1.35,
        fontweight=font_weight,
        bbox=bbox_style,
        clip_on=False,
        zorder=10,
    )

    print(f"[fit] {label}: slope = {fit.slope:+.5g}, intercept = {fit.intercept:+.5g}, "
          f"r = {fit.rvalue:+.3f} (p = {fit.pvalue:.4g}), R2 = {fit.rvalue ** 2:.3f}, "
          f"rho = {rho:+.3f} (p = {rho_p:.4g}), точек = {len(x)}")

    return fit


def plot_group_measure(subject_results, field, ylabel, suptitle, color, legend_label,
                       panels=None, individual=False, xlabel=CONTRAST_LABEL):
    """Полотно с зависимостью меры от контраста (ось X — rec["contrast"])."""
    cmap = plt.get_cmap(SUBJECT_CMAP)
    subject_colors = {rec["label"]: cmap(i % cmap.N) for i, rec in enumerate(subject_results)}
    line_scale = POSTER_LINE_SCALE if POSTER_MODE else 1.0
    GROUP_LINE_WIDTH = 2.0 * line_scale
    GROUP_HALO_WIDTH = 4.5 * line_scale
    SUBJECT_LINE_WIDTH = 1.0 * line_scale
    panels = DIRECTIONS if panels is None else panels
    single = len(panels) == 1
    def x_range(panel):
        values = [
            value for rec in subject_results
            for (direction, nominal), value in rec["contrast"].items()
            if nominal in CONTRASTS and (panel is None or direction == panel)
        ]
        return min(values), max(values)

    # Общая ось X, если диапазоны панелей совпадают (как у dE); иначе — своя у каждой.
    x_ranges = [x_range(panel) for panel in panels]
    shared_x = np.allclose(x_ranges, x_ranges[0], rtol=0.05, atol=1e-9)
    if shared_x:
        x_ranges = [(min(r[0] for r in x_ranges), max(r[1] for r in x_ranges))] * len(panels)

    if single:
        fig, axes = plt.subplots(
            1, 1, figsize=(8.5, 7) if POSTER_MODE else (7.5, 5.5),
            squeeze=False, layout="constrained",
        )
    else:
        fig, axes = plt.subplots(
            2, 2, figsize=(12, 10) if POSTER_MODE else (11, 8),
            sharey=True, squeeze=False, layout="constrained",
        )
    axes_flat = axes.flatten()

    for pos, (ax, d) in enumerate(zip(axes_flat, panels)):
        title = f"Direction {d}" if d is not None else "All directions pooled"
        fit_x, fit_y = [], []

        for rec in subject_results:
            xs, ys = [], []
            for c in CONTRASTS:
                value = subject_value(rec, field, d, c)
                if np.isnan(value):
                    continue
                xs.append(subject_contrast(rec, field, d, c))
                ys.append(value)

            fit_x += xs
            fit_y += ys

            if SHOW_SUBJECT_LINES and xs and not individual:
                ax.plot(
                    xs, ys,
                    linewidth=SUBJECT_LINE_WIDTH, color=subject_colors[rec["label"]],
                    alpha=SUBJECT_LINE_ALPHA, solid_capstyle="round", zorder=1,
                )

        xs, means, stds, counts = [], [], [], []
        for c in CONTRASTS:
            pairs = [
                (subject_contrast(rec, field, d, c), value)
                for rec in subject_results
                if not np.isnan(value := subject_value(rec, field, d, c))
            ]
            if not pairs:
                continue
            contrasts, values = zip(*pairs)
            xs.append(float(np.mean(contrasts)))
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            counts.append(len(values))

        container = ax.errorbar(
            xs, means, yerr=stds,
            color=color, linewidth=GROUP_LINE_WIDTH, zorder=5,
            marker="o", markersize=(7.0 * POSTER_LINE_SCALE if POSTER_MODE else 7.0),
            markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=(2.0 * POSTER_LINE_SCALE if POSTER_MODE else 2.0),
            elinewidth=(1.6 * POSTER_LINE_SCALE if POSTER_MODE else 1.6),
            capsize=(6 * POSTER_LINE_SCALE if POSTER_MODE else 6),
            capthick=(2.0 * POSTER_LINE_SCALE if POSTER_MODE else 2.0),
        )
        container.lines[0].set_path_effects(
            [pe.Stroke(linewidth=GROUP_HALO_WIDTH, foreground="white"), pe.Normal()]
        )
        for cap in container.lines[1]:
            cap.set_zorder(6)
        for bar in container.lines[2]:
            bar.set_zorder(6)

        fit_drawn = False
        if SHOW_FIT_LINE:
            fit_result = fit_and_annotate(ax, fit_x, fit_y, f"{suptitle} | {title}",
                                          title_prefix=title)
            fit_drawn = fit_result is not None

        if not POSTER_MODE and not individual:
            n_str = f"{min(counts)}" if counts and min(counts) == max(counts) else \
                    (f"{min(counts)}–{max(counts)}" if counts else "0")
            ax.text(
                0.98, 0.04, f"n = {n_str} subjects", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#8A8A8A",
            )

        if not fit_drawn:
            ax.set_title(title, loc="left", pad=8,
                         fontsize=11 * (POSTER_FONT_SCALE if POSTER_MODE else 1.0),
                         color="#333333")
        x_min, x_max = x_ranges[pos]
        x_padding = max(0.08 * (x_max - x_min), 0.1 if shared_x else 0.01)
        if xs and shared_x:
            ax.set_xticks(xs)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="x", labelbottom=single or pos >= 2 or not shared_x)
        ax.set_xlim(x_min - x_padding, x_max + x_padding)
        ax.grid(True, axis="y", linewidth=0.6, color="#DDDDDD", alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [Line2D(
        [0], [0], color=color, linewidth=GROUP_LINE_WIDTH, marker="o", markersize=7.0,
        markerfacecolor="white", markeredgecolor=color, markeredgewidth=2.0,
        label="Амплитуда" if individual else ("Mean ± SD" if POSTER_MODE else legend_label),
    )]
    if SHOW_FIT_LINE:
        handles.append(Line2D([0], [0], color="#333333", linewidth=1.2,
                              linestyle="--", label="Linear fit"))
    if SHOW_SUBJECT_LINES and not individual:
        handles.append(Line2D(
            [0], [0], color="#777777", linewidth=SUBJECT_LINE_WIDTH,
            alpha=SUBJECT_LINE_ALPHA, label="Thin lines: individual subjects",
        ))

    font_scale = POSTER_FONT_SCALE if POSTER_MODE else 1.0
    legend = fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
        ncol=min(len(handles), 2 if single else 3), frameon=False,
        fontsize=7 * font_scale if POSTER_MODE else 9,
    )
    x_label = fig.supxlabel(xlabel, y=0.1,
                           fontsize=9 * font_scale, color="#444444")
    fig.supylabel(ylabel, fontsize=9 * font_scale, color="#444444")
    fig.suptitle(suptitle, fontsize=9 * font_scale if POSTER_MODE else 13,
                 fontweight="bold", color="#333333")
    renderer = fig.canvas.get_renderer()
    legend_top = legend.get_window_extent(renderer).y1 / fig.bbox.height
    label_height = x_label.get_window_extent(renderer).height / fig.bbox.height
    x_label.set_y(legend_top + 0.015)
    bottom_margin = legend_top + label_height + 0.05
    fig.get_layout_engine().set(rect=(0, bottom_margin, 1, 1 - bottom_margin))
    return fig


def plot_peak_diagnostics(peak_diagnostics, annotate_peaks=False):
    n_diag = len(peak_diagnostics)
    n_diag_cols = min(TOPO_MAX_COLS, n_diag)
    n_diag_rows = int(np.ceil(n_diag / n_diag_cols))
    fig_peak_diag, axes_peak_diag = plt.subplots(
        n_diag_rows, n_diag_cols, figsize=(4.0 * n_diag_cols, 3.0 * n_diag_rows),
        squeeze=False, sharex=True,
    )
    axes_peak_diag = axes_peak_diag.flatten()

    for ax, rec in zip(axes_peak_diag, peak_diagnostics):
        t = rec["times"]
        y = rec["erp"]
        ax.plot(t, y, linewidth=1.3, color="#333333")
        ax.axvspan(*rec["p100_window"], alpha=0.14, color=AMP_COLOR)
        ax.axvspan(*rec["neg_window"], alpha=0.14, color=NEG_COLOR)
        p_i = int(np.argmin(np.abs(t - rec["p100_template"])))
        n_i = int(np.argmin(np.abs(t - rec["neg_template"])))
        ax.plot(t[p_i], y[p_i], "o", markersize=6, color=AMP_COLOR)
        ax.plot(t[n_i], y[n_i], "o", markersize=6, color=NEG_COLOR)
        if annotate_peaks:
            for idx, text, position, color, ha, va in (
                (p_i, "P100", (0.05, 0.94), AMP_COLOR, "left", "top"),
                (n_i, "N145", (0.95, 0.30), NEG_COLOR, "right", "bottom"),
            ):
                ax.annotate(
                    text, xy=(t[idx], y[idx]), xycoords="data",
                    xytext=position, textcoords="axes fraction",
                    ha=ha, va=va, fontsize=9, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color=color,
                                    linewidth=1.0, shrinkB=5),
                )
        ax.axhline(0, linewidth=0.7, color="#AAAAAA")
        ax.set_xlim(P100_TEMPLATE_WINDOW[0] - 15, NEG_TEMPLATE_END + 15)
        ax.set_title(
            f"{rec['label']} | P={rec['p100_template']:.0f} ms, N={rec['neg_template']:.0f} ms",
            fontsize=9,
        )
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("xDAWN amplitude (µV)")
        ax.grid(True, axis="x", linewidth=0.5, color="#E0E0E0")

    for ax in axes_peak_diag[n_diag:]:
        ax.axis("off")

    fig_peak_diag.suptitle("Automatic P100 -> negative peak templates and search windows",
                           fontsize=13, fontweight="bold")
    fig_peak_diag.tight_layout()

    return fig_peak_diag


def plot_topographies(topo_entries):
    n_subj = len(topo_entries)
    n_cols = min(TOPO_MAX_COLS, n_subj)
    n_rows = int(np.ceil(n_subj / n_cols))

    fig_topo, axes_topo = plt.subplots(
        n_rows, n_cols, figsize=(3.2 * n_cols, 3.6 * n_rows), squeeze=False
    )
    axes_topo = axes_topo.flatten()

    for ax, (label, pattern, info) in zip(axes_topo, topo_entries):
        picks = topomap_picks(info)
        if len(picks) < 4:
            ax.text(0.5, 0.5, "Недостаточно координат каналов", ha="center", transform=ax.transAxes)
            ax.set_title(label, fontsize=9)
            ax.axis("off")
            continue
        info_t = mne.pick_info(info, picks)
        sphere = TOPO_SPHERE if TOPO_SPHERE is not None else head_radius(info_t)

        im, cn = mne.viz.plot_topomap(
            pattern[picks],
            info_t,
            axes=ax,
            show=False,
            sphere=sphere,
            extrapolate="head",
            contours=6,
        )
        clip_to_head(ax, im, cn, sphere)
        ax.set_title(label, fontsize=9.5, color="#333333", pad=4)

    for ax in axes_topo[n_subj:]:
        ax.axis("off")

    fig_topo.suptitle("xDAWN Component Patterns by Subject", fontsize=13,
                      fontweight="bold", color="#222222")
    fig_topo.tight_layout()

    return fig_topo


def plot_results(subject_results, peak_diagnostics, topo_entries):
    """Строит групповые графики, диагностику окон и топографии."""
    if not subject_results:
        raise ValueError("Нет результатов испытуемых для графиков")
    apply_plot_style()
    n_subjects = len(subject_results)
    if SAVE_FIG:
        remove_latency_figures(figure_path("amplitude", n_subjects).parent)
    amp_label = "Amplitude (µV)" if AMP_NORM is None else "Normalized amplitude"
    measures = [
        ("amp", "amplitude", amp_label, "P100 Amplitude", AMP_COLOR),
        ("neg_amp", "neg_amplitude", amp_label, "N145 Amplitude", NEG_COLOR),
    ]
    for axis_key, axis in CONTRAST_AXES.items():
        axis_results = with_contrast_axis(subject_results, axis_key)
        for field, key, ylabel, title, color in measures:
            for panels, suffix in ((None, ""), ([None], "_pooled")):
                fig = plot_group_measure(
                    axis_results, field, ylabel,
                    f"{title} — {n_subjects} subjects\n{transition_title()}",
                    color, "Mean across subjects (±SD)", panels=panels, xlabel=axis["label"],
                )
                save_figure(fig, key + suffix, n_subjects, tight=not POSTER_MODE,
                            suffix=axis["suffix"])
    save_figure(plot_peak_diagnostics(peak_diagnostics), "peak_diagnostics", n_subjects)
    save_figure(plot_peak_diagnostics(peak_diagnostics, annotate_peaks=True),
                "peak_diagnostics_annotated", n_subjects)
    save_figure(plot_topographies(topo_entries), "topomaps", n_subjects)
    if SAVE_FIG:
        for diagnostic in peak_diagnostics:
            folder = result_directory(SAVE_DIR, int(diagnostic["center"])) / "component_selection" / diagnostic["label"]
            save_component_diagnostics(diagnostic, folder)
    plt.show()


def save_component_diagnostics(diagnostic, folder):
    """Оценки, средние ERP и паттерны всех кандидатов xDAWN."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scores = diagnostic["component_scores"]
    scores.assign(transition_mode=diagnostic.get("transition_mode", "unspecified")).to_csv(folder / "component_selection.csv", index=False)
    n = len(scores)
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9}):
        fig, axes = plt.subplots(n, 2, figsize=(10, 2.8 * n), squeeze=False, layout="constrained")
        for i, row in scores.iterrows():
            ax, topo_ax = axes[i]
            sign = row.sign if np.isfinite(row.sign) else 1
            ax.plot(diagnostic["times"], diagnostic["candidate_erps"][i] * sign, lw=1.2)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.axvspan(P100_TEMPLATE_WINDOW[0], NEG_TEMPLATE_END, alpha=0.08, color="C0")
            ax.set(xlim=(-200, 400), ylabel="xDAWN, мкВ")
            score = f"оценка {row.score:.2f}" if np.isfinite(row.score) else "нет подходящей пары / фона"
            ax.set_title(f"Компонента {int(row.component)} · {score}" + (" · ВЫБРАНА" if row.selected else ""), fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.15)
            picks = topomap_picks(diagnostic["info"])
            if len(picks) >= 4:
                info = mne.pick_info(diagnostic["info"], picks)
                mne.viz.plot_topomap(diagnostic["patterns"][i, picks] * sign, info,
                                    axes=topo_ax, show=False, contours=0)
                topo_ax.set_title("Пространственный паттерн xDAWN", fontsize=9)
            else:
                topo_ax.text(0.5, 0.5, "Недостаточно координат каналов", ha="center", transform=topo_ax.transAxes)
                topo_ax.axis("off")
        axes[-1, 0].set_xlabel("Время после смены цвета, мс")
        fig.suptitle(f"Испытуемый от {diagnostic['label']} · центр {diagnostic['center']}\nВыбор компоненты xDAWN", fontsize=13)
        fig.savefig(folder / "component_candidates.png", dpi=SAVE_DPI)
        plt.close(fig)
