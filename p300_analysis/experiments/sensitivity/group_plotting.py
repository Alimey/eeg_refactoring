"""Групповая зависимость SNR от ΔE и хитмапа соседних контрастов."""

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

from config import DIRECTIONS
from sensitivity.group import ADJACENT_CONTRASTS
from sensitivity.plotting import MISSING, plt


def plot_group_curve(curve, center, transition):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, layout="constrained")
    fig.suptitle(f"SNR от контраста · центр {center}\n{transition} · среднее по участникам ± SD")
    for axis, direction in zip(axes.flat, DIRECTIONS):
        rows = curve[curve.direction == direction]
        axis.set_title(direction, fontweight="bold")
        axis.grid(axis="y", color="#e4e9ef")
        axis.set_axisbelow(True)
        axis.plot(rows.mean_actual_dE, rows.mean_snr_linear, "o-", color="#126f9a")
        spread = rows[rows.sd_snr_linear.notna()]
        axis.errorbar(spread.mean_actual_dE, spread.mean_snr_linear, yerr=spread.sd_snr_linear,
                      fmt="none", color="#126f9a", capsize=4)
        available = rows[rows.n_participants > 0]
        axis.set_xticks(available.mean_actual_dE, [
            f"{row.mean_actual_dE:.2f}\n({row.nominal_dE})"
            for row in available.itertuples(index=False)
        ])
        if available.empty:
            axis.text(.5, .5, "Нет данных", ha="center", transform=axis.transAxes)
    fig.supxlabel("Фактическое ΔE (номинальное в скобках)")
    fig.supylabel("Линейный SNR")
    return fig


def plot_group_heatmap(comparisons, center, transition, alpha):
    index = ["direction", "nominal_dE_lower", "nominal_dE_higher"]
    by_pair = comparisons.set_index(index)
    values = np.full((len(DIRECTIONS), len(ADJACENT_CONTRASTS)), np.nan)
    labels = np.empty_like(values, dtype=object)
    for i, direction in enumerate(DIRECTIONS):
        for j, (lower, higher) in enumerate(ADJACENT_CONTRASTS):
            row = by_pair.loc[(direction, lower, higher)]
            if np.isfinite(row.p_holm):
                values[i, j] = row.mean_snr_difference
                star = " *" if row.status == "significant" else ""
                labels[i, j] = (f"{row.mean_snr_difference:+.2f}{star}\n"
                                f"p = {row.p_raw:.3g}\n"
                                f"p Холма = {row.p_holm:.3g} · n = {row.n_participants}")
            else:
                labels[i, j] = f"—\nn = {row.n_participants}"

    available = values[np.isfinite(values)]
    limit = max(np.abs(available), default=0) or 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu").with_extremes(bad=MISSING)
    fig, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    fig.suptitle(f"Соседние контрасты · центр {center}\n{transition} · парное сравнение участников")
    image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    axis.set_yticks(range(len(DIRECTIONS)), DIRECTIONS)
    axis.set_xticks(range(len(ADJACENT_CONTRASTS)),
                    [f"{lower} → {higher}" for lower, higher in ADJACENT_CONTRASTS])
    axis.set_xlabel("Номинальный ΔE")
    axis.tick_params(length=0)
    for (i, j), label in np.ndenumerate(labels):
        color = "white" if abs(values[i, j]) > .65 * limit else "#172438"
        axis.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(image, ax=axis, shrink=.95, label="Средняя разность SNR (больший ΔE − меньший ΔE)")
    fig.legend(handles=[Patch(facecolor=MISSING, label="Сравнение недоступно")],
               title=f"* p Холма < {alpha:g} · n — число участников в паре",
               loc="outside lower center", frameon=False)
    return fig
