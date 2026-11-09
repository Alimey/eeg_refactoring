"""Отдельный эксперимент: STRESS, Пирсон и Спирмен для ΔE и величины VEP."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_scope import configure_experiment, transition_mode, transition_title
from config import AMP_NORM
from color_distance.analysis import condition_means, subject_table
from contrasts import load_subject_contrasts
from group_analysis import collect_subject_results, normalize_amplitudes
from stress_analysis import settings as cfg
from stress_analysis.metrics import metrics_table
from stress_analysis.plots import plot_metrics

PEAKS = {"neg_amp": "N145", "amp": "P100"}


def save_results(table, folder, source=None):
    required = {"center", "recording", "direction", "nominal_dE", "amplitude", "distance", *cfg.DE_COLUMNS}
    if required - set(table.columns):
        raise ValueError(f"В subject_values.csv нет столбцов: {sorted(required - set(table.columns))}")
    if table.empty or table.duplicated(["center", "recording", "direction", "nominal_dE"]).any():
        raise ValueError("Таблица пуста или содержит повтор человека и условия")
    sign = -1 if cfg.FIELD == "neg_amp" else 1
    if not np.allclose(table.distance, sign * table.amplitude, equal_nan=True):
        raise ValueError("Знак distance в CSV не соответствует FIELD: N145 требует −amplitude, P100 — amplitude")
    if not np.isfinite(table[list(cfg.DE_COLUMNS)].to_numpy(float)).all():
        raise ValueError("В исходной таблице есть нечисловые или отсутствующие ΔE")
    means = condition_means(table, de_columns=tuple(cfg.DE_COLUMNS))
    if means.empty:
        raise ValueError("Нет условий с конечными амплитудами")
    metrics = metrics_table(means, cfg.DE_COLUMNS)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "subject_values.csv", index=False)
    means.to_csv(folder / "condition_means.csv", index=False)
    metrics.to_csv(folder / "metrics.csv", index=False)
    metadata = dict(field=cfg.FIELD, transition_mode=transition_mode(),
                    amplitude_normalization=str(AMP_NORM) if source is None else "as_in_input_table",
                    source=str(source) if source is not None else "EEG",
                    stress_variant="signed_response_free_scale_v1",
                    recordings=table[["center", "recording"]].drop_duplicates().to_dict("records"),
                    stress_definition="100*sqrt(sum((dE-F*response)^2)/sum((F*response)^2)); F=sum(dE^2)/sum(dE*response)")
    (folder / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    for column, label in cfg.DE_COLUMNS.items():
        subset = metrics[metrics.dE_column == column]
        ylabel = f"{'−' if sign < 0 else ''}{PEAKS[cfg.FIELD]}, среднее по людям"
        fig = plot_metrics(means, subset, column, "ΔE", ylabel,
                           f"{PEAKS[cfg.FIELD]} и цветовое различие · {transition_title()}")
        fig.savefig(folder / f"stress_vs_{column}.png", dpi=cfg.DPI)
        plt.close(fig)
        row = subset[subset.scope == "all"].iloc[0]
        print(f"{label}: N={row.n_points}, r={row.pearson_r:+.3f}, ρ={row.spearman_rho:+.3f}, "
              f"STRESS={row.stress:.2f} ({row.stress_status}), F={row.stress_scale:+.3g}, "
              f"отрицательных средних ответов: {row.n_negative_response}", flush=True)
    return means, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cfg.RESULTS_DIR)
    parser.add_argument("--from-table", nargs="?", const="", metavar="CSV",
                        help="Без EEG: subject_values.csv по заданному пути или из папки результатов этого эксперимента")
    args = parser.parse_args()
    if cfg.FIELD not in PEAKS:
        parser.error('FIELD должен быть "neg_amp" или "amp"')
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    folder = args.output_dir / transition_mode() / PEAKS[cfg.FIELD]
    source = None
    if args.from_table is not None:
        source = Path(args.from_table) if args.from_table else folder / "subject_values.csv"
        table = pd.read_csv(source)
        print("Используется состав группы и нормировка из CSV; FIELD и режим должны соответствовать исходной таблице.")
    else:
        results, _, _ = collect_subject_results(subjects)
        normalize_amplitudes(results, AMP_NORM)
        de = {(rec["center"], rec["label"]): {
            column: load_subject_contrasts(rec["center"], rec["label"], column=column) for column in cfg.DE_COLUMNS
        } for rec in results}
        table = subject_table(results, de, field=cfg.FIELD, sign=-1 if cfg.FIELD == "neg_amp" else 1)
    save_results(table, folder, source=source)
    print(f"Результаты: {folder}", flush=True)


if __name__ == "__main__":
    main()
