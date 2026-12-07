"""HTML-отчёт, таблицы и график индивидуальных значений STRESS."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis_scope import TRANSITION_TITLES


TITLES = {"interobserver": "Межиндивидуальный STRESS", "intraobserver": "Внутрииндивидуальный STRESS"}
STATUSES = {
    "ok": "Рассчитан",
    "negative_scale": "Отрицательный масштаб",
    "orthogonal_vectors": "Ортогональные векторы",
    "zero_vector": "Нулевой вектор",
    "too_few_pairs": "Недостаточно пар",
}
COLUMNS = {
    "center": "Центр", "recording": "Запись", "component": "Компонента xDAWN", "peak": "Пик",
    "stress": "STRESS", "stress_scale": "Масштаб", "stress_status": "Статус",
    "n_points": "Условия", "n_reference_subjects": "Участников в эталоне",
    "mean_stress": "Средний STRESS", "n_subjects": "Участников",
    "valid_subjects": "Оценок STRESS",
}


def report_subtitle(scope, mode):
    group = "Все центры" if scope == "all_centers" else f"Центр {scope}"
    return f"{group} · {TRANSITION_TITLES[mode]}"


def plot_stress(individual, summary, path, dpi, *, kind, scope, mode):
    peaks = summary["peak"].tolist()
    first = individual[individual.peak == peaks[0]]
    positions = range(len(first))
    labels = [f"{center} / {recording}" for center, recording in zip(first.center, first.recording)]
    fig, axes = plt.subplots(1, len(peaks), sharey=True, figsize=(10, 2.55 + 0.36 * len(first)))
    fig.suptitle(f"{TITLES[kind]}\n{report_subtitle(scope, mode)}")
    for ax, peak, mean in zip(axes, peaks, summary.mean_stress):
        rows = individual[individual.peak == peak]
        valid = rows.stress.notna()
        ordinary = valid & rows.stress_status.ne("negative_scale")
        reversed_sign = valid & ~ordinary
        ax.scatter(rows.stress[ordinary], [i for i in positions if ordinary.iloc[i]],
                   color="#176b87", zorder=3)
        if reversed_sign.any():
            ax.scatter(rows.stress[reversed_sign], [i for i in positions if reversed_sign.iloc[i]],
                       color="#ad5526", marker="x", label="Отрицательный масштаб", zorder=3)
        if pd.notna(mean):
            ax.axvline(mean, linestyle="--", color="#425266", label=f"Среднее {mean:.2f}")
        ax.set(xlim=(-3, 103), xticks=[0, 25, 50, 75, 100], xlabel="STRESS", title=peak)
        ax.grid(alpha=0.22)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.11), frameon=False, fontsize=8)
    axes[0].set_yticks(list(positions), labels)
    axes[0].invert_yaxis()
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)


def html_table(frame):
    return frame.rename(columns=COLUMNS).to_html(index=False, border=0, na_rep="—",
                                                  float_format=lambda value: f"{value:.4f}")


def save_report(folder, kind, scope, mode, individual, pairs, dpi, seed=None):
    individual = pd.DataFrame(individual)
    pairs = pd.DataFrame(pairs)
    groups = individual.groupby("peak", sort=False).stress
    summary = groups.agg(mean_stress="mean", n_subjects="size", valid_subjects="count").reset_index()
    summary.loc[summary.valid_subjects != summary.n_subjects, "mean_stress"] = float("nan")
    summary.insert(0, "scope", scope)
    folder.mkdir(parents=True, exist_ok=True)
    individual.to_csv(folder / "individual_stress.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)
    pairs.to_csv(folder / "amplitude_pairs.csv", index=False)
    title = TITLES[kind]
    subtitle = report_subtitle(scope, mode)
    plot_stress(individual, summary, folder / "stress.png", dpi, kind=kind, scope=scope, mode=mode)

    shown = individual[[column for column in COLUMNS if column in individual]]
    shown = shown.assign(stress_status=shown.stress_status.map(STATUSES))
    details = (f"Начальное значение разбиения — {seed}." if seed is not None
               else "Эталон каждого участника — средние амплитуды остальных участников.")
    report = f"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ background: #f3f6fa; color: #182b3a; margin: 0; font: 16px/1.55 system-ui, sans-serif; }}
main {{ max-width: 1080px; padding: 28px 16px 56px; margin: auto; }}
section {{ background: white; border: 1px solid #dae3ec; border-radius: 12px;
           margin: 18px 0; padding: 18px; overflow-x: auto; }}
h1, h2 {{ margin: 0 0 10px; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 9px; white-space: nowrap; border-bottom: 1px solid #dae3ec; }}
th, tbody tr:nth-child(even) {{ background: #f1f6fa; }}
img {{ width: 100%; height: auto; }}
a {{ color: #17607a; }}
</style>
<main>
<h1>{title}</h1>
<p>{subtitle}. {details}</p>
<section><h2>Среднее по участникам</h2>
{html_table(summary.drop(columns="scope"))}</section>
<section><h2>По участникам</h2>
<p>Столбец «Условия» показывает число пар амплитуд, которые вошли в оценку.</p>
{html_table(shown)}</section>
<section><h2>Значения STRESS</h2>
<img src="stress.png" alt="STRESS по записям для P100 и N145 с линиями средних">
<p>Меньшее значение означает большее сходство по форме. Крестик отмечает отрицательный
масштаб, при котором профили могут иметь противоположный знак.
Прочерк означает, что оценка или среднее не определены.</p></section>
<p><a href="summary.csv">Сводка CSV</a> · <a href="individual_stress.csv">Оценки CSV</a> ·
<a href="amplitude_pairs.csv">Амплитуды и число эпох CSV</a></p>
</main>
</html>
"""
    (folder / "report.html").write_text(report, encoding="utf-8")
