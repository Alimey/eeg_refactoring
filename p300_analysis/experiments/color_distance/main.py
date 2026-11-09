"""
Амплитуда N145 (или P100), усреднённая по людям, для каждой тройки
(центр, направление, контраст) — 40 значений — и её зависимость от dE CAM16-UCS.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis_scope import configure_experiment, transition_mode
from config import AMP_NORM
from contrasts import load_subject_contrasts
from group_analysis import collect_subject_results, normalize_amplitudes
from color_distance import settings as cfg
from color_distance.analysis import condition_means, correlation_table, subject_table
from color_distance.plots import plot_distance

PEAK_NAMES = {"neg_amp": "N145", "amp": "P100"}


def output_folder(root=cfg.RESULTS_DIR):
    return Path(root) / transition_mode() / PEAK_NAMES[cfg.FIELD]


def ylabel():
    unit = "мкВ" if AMP_NORM is None else "норм. ед."
    sign = "−" if cfg.DISTANCE_SIGN < 0 else ""
    return f"{sign}{PEAK_NAMES[cfg.FIELD]}, среднее по людям ({unit})"


def save_results(table, folder):
    """Таблицы и графики из подробной таблицы по людям (её можно сохранить и пересчитать)."""
    folder.mkdir(parents=True, exist_ok=True)
    means = condition_means(table)
    stats_table = correlation_table(table, means)
    table.to_csv(folder / "subject_values.csv", index=False)
    means.to_csv(folder / "condition_means.csv", index=False)
    stats_table.to_csv(folder / "correlations.csv", index=False)
    for column, label in cfg.DE_COLUMNS.items():
        column_stats = stats_table[stats_table.dE_column == column]
        row = column_stats[column_stats.scope == "all"].iloc[0]
        fig = plot_distance(means, column, label, column_stats, ylabel())
        fig.savefig(folder / f"distance_vs_{column}.png", dpi=cfg.DPI)
        plt.close(fig)
        print(f"{label}: {row.n_points} условий, r = {row.pearson_r:+.3f} (p = {row.pearson_p:.3g}), "
              f"ρ = {row.spearman_rho:+.3f} (p = {row.spearman_p:.3g})", flush=True)
    return means, stats_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.RESULTS_DIR))
    parser.add_argument("--from-table", action="store_true",
                        help="Без ЭЭГ: пересчитать из сохранённой subject_values.csv")
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    folder = output_folder(args.output_dir)
    if args.from_table:
        table = pd.read_csv(folder / "subject_values.csv")
    else:
        results, _, _ = collect_subject_results(subjects)
        normalize_amplitudes(results, AMP_NORM)
        de = {(rec["center"], rec["label"]): {column: load_subject_contrasts(rec["center"], rec["label"], column=column)
                                              for column in cfg.DE_COLUMNS}
              for rec in results}
        table = subject_table(results, de)
    centers = sorted(table.center.unique())
    if len(centers) < 2:
        print(f"Внимание: в SUBJECTS только центр {centers}, условий будет 20, а не 40.", flush=True)
    means, _ = save_results(table, folder)
    print(f"Условий: {len(means)}; результаты: {folder}", flush=True)


if __name__ == "__main__":
    main()
