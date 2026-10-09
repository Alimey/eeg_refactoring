"""Групповые графики, диагностика окон и топографии xDAWN."""

from pathlib import Path
import mne
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from scipy import stats
from group_analysis import subject_value
from config import (
    AMP_COLOR,
    AMP_NORM,
    CONTRASTS,
    DIRECTIONS,
    FIG_NAMES,
    LAT_COLOR,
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
    SUBJECT_CMAP,
    SUBJECT_LINE_ALPHA,
    TOPO_MAX_COLS,
    TOPO_SPHERE,
)


def apply_plot_style():
    """Общий стиль экрана и постера без повторения словарей настроек."""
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
    """
    Индексы каналов с реальными координатами в монтаже.

    Каналы, которых физически не было в записи (нет позиции в монтаже: NaN или
    нулевые координаты), в топографию не попадают — иначе интерполяция строится
    по несуществующим электродам.
    """
    picks = []
    for idx, ch in enumerate(info["chs"]):
        loc = ch["loc"][:3]
        if np.all(np.isfinite(loc)) and not np.allclose(loc, 0.0):
            picks.append(idx)
    return picks


def head_radius(info, margin=1.03):
    """
    Радиус головы, при котором все электроды попадают внутрь контура.

    Повторяет проекцию MNE (азимутальная равнопромежуточная): 2D-радиус
    электрода = полярный угол * |loc| / (pi/2). Электроды ниже экватора
    (Fp1/Fp2, TP9/TP10) при фиксированном радиусе 0.095 уезжают за окружность —
    отсюда точки "на носу".
    """
    loc = np.array([ch["loc"][:3] for ch in info["chs"]])
    r = np.linalg.norm(loc, axis=1)
    pol = np.arccos(np.clip(loc[:, 2] / r, -1.0, 1.0))
    return float(np.max(pol * r / (np.pi / 2.0)) * margin)


def clip_to_head(ax, im, cn, sphere):
    """
    Обрезает интерполяцию и изолинии окружностью головы.

    Даже с extrapolate="head" MNE растягивает маску до самых дальних электродов
    (TP9/TP10 и другие ниже экватора проецируются за контур головы), из-за чего
    цвет вылезает наружу. Здесь на артистов вешается clip-path ровно по той
    окружности, которой нарисована голова.
    """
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


def figure_path(key, n_subjects):
    """Путь картинки по ключу из FIG_NAMES с подстановкой {n} / {norm}."""
    fields = {"n": n_subjects, "norm": AMP_NORM}
    return Path(SAVE_DIR.format(**fields)) / FIG_NAMES[key].format(**fields)


def save_figure(fig, key, n_subjects, tight=True):
    """Сохраняет фигуру, создавая папку при необходимости."""
    if not SAVE_FIG:
        return
    path = figure_path(key, n_subjects)
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches=bbox)
    print(f"сохранено: {path}")


def fit_and_annotate(ax, points_x, points_y, label, title_prefix=None):
    """Аппроксимирующая прямая по точкам отдельных испытуемых + статистика связи."""
    if len(points_x) < 3 or len(np.unique(points_x)) < 2:
        return None

    x = np.asarray(points_x, dtype=float)
    y = np.asarray(points_y, dtype=float)

    # Описательная регрессия: повторные измерения не являются независимыми.
    fit = stats.linregress(x, y)
    rho, rho_p = stats.spearmanr(x, y)

    x_line = np.array([min(CONTRASTS) - 1.0, max(CONTRASTS) + 1.0])
    ax.plot(
        x_line, fit.slope * x_line + fit.intercept,
        linewidth=(1.2 * POSTER_LINE_SCALE if POSTER_MODE else 1.2),
        linestyle="--", color="#333333", alpha=0.85, zorder=4,
    )

    if POSTER_MODE:
        stat_line = f"r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g})"
        annotation = f"{title_prefix}\n{stat_line}" if title_prefix else stat_line
        annotation_fontsize = 9 * POSTER_FONT_SCALE * 0.95
    else:
        annotation = (
            f"y = {fit.slope:+.4g}·dE {fit.intercept:+.4g}\n"
            f"Pearson r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g}), R² = {fit.rvalue ** 2:.2f}\n"
            f"Spearman ρ = {rho:+.2f} (p = {rho_p:.3g})"
        )
        annotation_fontsize = 8

    if POSTER_MODE:
        text_color = "#222222"
        bbox_style = dict(boxstyle="round,pad=0.45", facecolor="white",
                          edgecolor="#333333", linewidth=1.6 * POSTER_LINE_SCALE,
                          alpha=0.95)
        font_weight = "bold"
    else:
        text_color = "#444444"
        bbox_style = dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#DDDDDD", alpha=0.85)
        font_weight = "normal"

    ax.text(
        0.02, 1.16,
        annotation,
        transform=ax.transAxes, ha="left", va="top",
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
                       panels=None):
    """Полотно с зависимостью меры от контраста."""
    cmap = plt.get_cmap(SUBJECT_CMAP)
    subject_colors = {rec["label"]: cmap(i % cmap.N) for i, rec in enumerate(subject_results)}
    line_scale = POSTER_LINE_SCALE if POSTER_MODE else 1.0
    GROUP_LINE_WIDTH = 2.0 * line_scale
    GROUP_HALO_WIDTH = 4.5 * line_scale
    SUBJECT_LINE_WIDTH = 1.0 * line_scale
    panels = DIRECTIONS if panels is None else panels
    single = len(panels) == 1

    if single:
        fig, axes = plt.subplots(1, 1, figsize=(7.5, 5.5), squeeze=False)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True,
                                 squeeze=False)
    axes_flat = axes.flatten()

    for pos, (ax, d) in enumerate(zip(axes_flat, panels)):
        title = f"Direction {d}" if d is not None else "All directions pooled"
        fit_x, fit_y = [], []

        # --- отдельные испытуемые ---
        for rec in subject_results:
            xs, ys = [], []
            for c in CONTRASTS:
                value = subject_value(rec, field, d, c)
                if np.isnan(value):
                    continue
                xs.append(c)
                ys.append(value)

            fit_x += xs
            fit_y += ys

            if SHOW_SUBJECT_LINES and xs:
                ax.plot(
                    xs, ys,
                    linewidth=SUBJECT_LINE_WIDTH, color=subject_colors[rec["label"]],
                    alpha=SUBJECT_LINE_ALPHA, solid_capstyle="round", zorder=1,
                )

        # --- среднее по группе ---
        xs, means, stds, counts = [], [], [], []
        for c in CONTRASTS:
            values = [
                v for v in (subject_value(rec, field, d, c) for rec in subject_results)
                if not np.isnan(v)
            ]
            if not values:
                continue
            xs.append(c)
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
        # Обводка вешается ТОЛЬКО на саму линию: на усах она съедала кресты.
        # Усы и капсы вместо этого поднимаются над линией по zorder.
        container.lines[0].set_path_effects(
            [pe.Stroke(linewidth=GROUP_HALO_WIDTH, foreground="white"), pe.Normal()]
        )
        for cap in container.lines[1]:
            cap.set_zorder(6)
        for bar in container.lines[2]:
            bar.set_zorder(6)

        # --- аппроксимирующая прямая ---
        fit_drawn = False
        if SHOW_FIT_LINE:
            poster_title = title if (POSTER_MODE and not single) else None
            fit_result = fit_and_annotate(ax, fit_x, fit_y, f"{suptitle} | {title}",
                                          title_prefix=poster_title)
            fit_drawn = fit_result is not None

        if not POSTER_MODE:
            n_str = f"{min(counts)}" if counts and min(counts) == max(counts) else \
                    (f"{min(counts)}–{max(counts)}" if counts else "0")
            ax.text(
                0.98, 0.04, f"n = {n_str} subjects", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#8A8A8A",
            )

        if not POSTER_MODE:
            ax.set_title(title, loc="left", pad=8, fontsize=11, color="#333333")
        elif not single and not fit_drawn:
            ax.set_title(title, loc="left", pad=8,
                         fontsize=11 * POSTER_FONT_SCALE, color="#333333")
        ax.set_xticks(CONTRASTS)
        ax.set_xlim(min(CONTRASTS) - 1.5, max(CONTRASTS) + 1.5)
        ax.grid(True, axis="y", linewidth=0.6, color="#DDDDDD", alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # В POSTER_MODE подписи осей X и Y убраны целиком (мелкий текст,
        # суть графика и так ясна из контекста постера рядом с картинкой).
        if not POSTER_MODE and (single or pos >= 2):
            ax.set_xlabel("Contrast (dE)")
        if not POSTER_MODE and (single or pos % 2 == 0):
            ax.set_ylabel(ylabel)

    if POSTER_MODE:
        fig.tight_layout()
        top_margin = 0.82 if single else 0.80
        fig.subplots_adjust(top=top_margin)
        return fig

    # Легенда собирается вручную: групповая кривая + по строке на испытуемого
    handles = [Line2D(
        [0], [0], color=color, linewidth=GROUP_LINE_WIDTH, marker="o", markersize=7.0,
        markerfacecolor="white", markeredgecolor=color, markeredgewidth=2.0,
        label=legend_label,
    )]
    if SHOW_FIT_LINE:
        handles.append(Line2D([0], [0], color="#333333", linewidth=1.2,
                              linestyle="--", label="Linear fit"))
    if SHOW_SUBJECT_LINES:
        handles += [
            Line2D([0], [0], color=subject_colors[rec["label"]],
                   linewidth=SUBJECT_LINE_WIDTH + 0.8, alpha=SUBJECT_LINE_ALPHA + 0.25,
                   label=rec["label"])
            for rec in subject_results
        ]

    n_col = min(len(handles), 5)
    n_legend_rows = int(np.ceil(len(handles) / n_col))
    fig.legend(
        handles=handles, loc="lower center", ncol=n_col,
        frameon=False, bbox_to_anchor=(0.5, 0.0),
    )

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", color="#222222")
    fig.tight_layout(rect=(0, 0.02 + 0.045 * n_legend_rows, 1, 1))
    return fig


def plot_peak_diagnostics(peak_diagnostics):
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
        ax.axvspan(*rec["neg_window"], alpha=0.14, color=LAT_COLOR)
        p_i = int(np.argmin(np.abs(t - rec["p100_template"])))
        n_i = int(np.argmin(np.abs(t - rec["neg_template"])))
        ax.plot(t[p_i], y[p_i], "o", markersize=6, color=AMP_COLOR)
        ax.plot(t[n_i], y[n_i], "o", markersize=6, color=LAT_COLOR)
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
    """Те же восемь групповых полотен, окна пиков и топографии."""
    if not subject_results:
        raise ValueError("Нет результатов испытуемых для графиков")
    apply_plot_style()
    n_subjects = len(subject_results)
    amp_label = "P100 Peak Amplitude (µV)" if AMP_NORM is None else \
                f"P100 Peak Amplitude (normalized, {AMP_NORM} P100 mean)"
    neg_label = "Post-P100 negative Peak Amplitude (µV)" if AMP_NORM is None else \
                f"Post-P100 negative Peak Amplitude (normalized, {AMP_NORM} |NEG| mean)"
    measures = [
        ("amp", "amplitude", amp_label, "P100 Amplitude", AMP_COLOR),
        ("lat", "latency", "P100 Peak Latency (ms)", "P100 Latency", LAT_COLOR),
        ("neg_amp", "neg_amplitude", neg_label, "post-P100 negative Amplitude", AMP_COLOR),
        ("neg_lat", "neg_latency", "Post-P100 negative Peak Latency (ms)", "post-P100 negative Latency", LAT_COLOR),
    ]
    for field, key, ylabel, title, color in measures:
        for panels, suffix in ((None, ""), ([None], "_pooled")):
            fig = plot_group_measure(
                subject_results, field, ylabel,
                f"Group {title} vs Contrast — {n_subjects} subjects",
                color, "Mean across subjects (±SD)", panels=panels,
            )
            save_figure(fig, key + suffix, n_subjects, tight=not POSTER_MODE)
    save_figure(plot_peak_diagnostics(peak_diagnostics), "peak_diagnostics", n_subjects)
    save_figure(plot_topographies(topo_entries), "topomaps", n_subjects)
    plt.show()
