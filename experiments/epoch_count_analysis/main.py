"""SNR и корреляции показателей VEP от числа эпох на человека."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from config import DATA_FOLDERS_DICT
from contrasts import load_subject_contrasts
from data_loading import person_process
from component_selection import remove_latency_figures
from analysis_scope import configure_experiment, result_directory
from epoch_count_analysis.analysis import analyze
from epoch_count_analysis.counts import epoch_counts, epoch_usage
from epoch_count_analysis.correlations import analyze_correlations
from epoch_count_analysis.group import analyze_group
from epoch_count_analysis.losses import correlation_losses
from epoch_count_analysis.plots import plot_correlations, plot_snr
from epoch_count_analysis import settings as cfg
from epoch_count_analysis.settings import RESULTS_DIR, SETTINGS



def analyze_subject(center, person_index, output_root, settings):
    recording = DATA_FOLDERS_DICT[center][person_index]
    folder = result_directory(output_root, int(center)) / recording
    contrasts = load_subject_contrasts(center, recording)
    print(f"\n=== Число эпох: center {center} / {recording} ===", flush=True)
    print("  Загрузка и предобработка записи", flush=True)
    epochs = person_process(center, recording)
    summary, data = analyze(epochs, center, person_index, recording, contrasts, settings)
    data["epoch_counts"] = epoch_counts(epochs, center, recording, settings)
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "summary.csv", index=False)
    data["component_selection"].to_csv(folder / "component_selection.csv", index=False)
    plot_snr(summary, folder, settings)
    print(f"  Сохранено: {folder}", flush=True)
    return summary, data


def run(subjects, output_root=RESULTS_DIR, settings=SETTINGS, plots_only=False):
    settings.validate()
    summaries, errors = [], []
    group_data, failed_centers = {}, set()
    for center, person_index in subjects:
        recording = DATA_FOLDERS_DICT[center][person_index]
        try:
            if plots_only:
                folder = result_directory(output_root, int(center)) / recording
                summary = pd.read_csv(folder / "summary.csv")
                plot_snr(summary, folder, settings)
                print(f"График обновлён: {folder}", flush=True)
            else:
                summary, data = analyze_subject(center, person_index, output_root, settings)
                group_data.setdefault(center, []).append(data)
            summaries.append(summary)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            failed_centers.add(center)
            errors.append(f"center {center} / {recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    for center in sorted({c for c, _ in subjects}):
        folder = result_directory(output_root, int(center))
        remove_latency_figures(folder)
        counts = [record["epoch_counts"] for record in group_data.get(center, []) if "epoch_counts" in record]
        if counts:
            folder.mkdir(parents=True, exist_ok=True)
            pd.concat(counts, ignore_index=True).to_csv(folder / "epoch_counts.csv", index=False)
        if center in failed_centers:
            print(f"Групповой расчёт центра {center} пропущен: не обработаны все выбранные люди", flush=True)
            continue
        try:
            if plots_only:
                path = folder / "group_summary.csv"
                if not path.is_file():
                    print(f"Нет {path}: для группового ERP нужен запуск без --plots-only", flush=True)
                    continue
                group_summary = pd.read_csv(path)
                expected = {DATA_FOLDERS_DICT[c][i] for c, i in subjects if c == center}
                if any(set(names.split(";")) != expected for names in group_summary.recordings):
                    raise ValueError("Состав сохранённой группы отличается: запустите анализ без --plots-only")
            elif len(group_data.get(center, [])) >= 2:
                group_summary = analyze_group(group_data[center], settings)
                if group_summary.empty:
                    raise ValueError("Нет общих доступных N и условий для всех выбранных испытуемых")
                group_summary.to_csv(folder / "group_summary.csv", index=False)
            else:
                print(f"Центр {center}: для группового ERP нужны минимум два испытуемых", flush=True)
                continue
            plot_snr(group_summary, folder, settings, group=True)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"Групповой ERP, center {center}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
        try:
            if plots_only:
                path = folder / "correlations.csv"
                if not path.is_file():
                    raise ValueError("Нет correlations.csv: для корреляций нужен запуск без --plots-only")
                correlations = pd.read_csv(path)
                expected = {DATA_FOLDERS_DICT[c][i] for c, i in subjects if c == center}
                if any(set(names.split(";")) != expected for names in correlations.recordings):
                    raise ValueError("Состав сохранённой группы отличается: запустите анализ без --plots-only")
            else:
                correlations = analyze_correlations(group_data[center], settings)
                correlations.to_csv(folder / "correlations.csv", index=False)
                epoch_usage(group_data[center], settings, sorted(correlations.n.unique())).to_csv(
                    folder / "epoch_usage.csv", index=False)
            plot_correlations(correlations, folder, settings)
            losses = correlation_losses(correlations)
            losses.to_csv(folder / 'correlation_losses.csv', index=False)
            if not losses.empty:
                plot_correlations(losses, folder, settings, loss=True)
                missing = losses[losses.pearson_loss_status == 'missing_reference'].direction.unique()
                if len(missing):
                    print(f"Потери, центр {center}: нет эталона N=200 для {', '.join(missing)}", flush=True)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"Корреляции, center {center}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    return summaries, errors


def count_only(subjects, output_root, settings):
    settings.validate()
    tables, errors = [], []
    for center, index in subjects:
        recording = DATA_FOLDERS_DICT[center][index]
        print(f"\n=== Подсчёт эпох: center {center} / {recording} ===", flush=True)
        try:
            epochs = person_process(center, recording)
            table = epoch_counts(epochs, center, recording, settings)
            tables.append(table)
            print(f"  Эпох: {len(epochs)}, без меток: {table.unmatched_epochs_in_recording.iloc[0]}, "
                  f"на условие: {table.available_epochs.min()}–{table.available_epochs.max()}", flush=True)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"{recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    for center in sorted({c for c, _ in subjects}):
        frames = [table for table in tables if int(table.center.iloc[0]) == center]
        if frames:
            folder = result_directory(output_root, int(center))
            folder.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_csv(folder / "epoch_counts.csv", index=False)
            print(f"Таблица: {folder / 'epoch_counts.csv'}", flush=True)
    return tables, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--repeats", type=int, default=SETTINGS.repeats)
    parser.add_argument("--output-dir", type=Path, default=Path(RESULTS_DIR))
    parser.add_argument("--plots-only", action="store_true", help="Обновить графики из готовых CSV")
    parser.add_argument("--counts-only", action="store_true", help="Только подсчитать эпохи, без xDAWN и SNR")
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    if args.center is not None:
        subjects = [(args.center, i) for i in range(len(DATA_FOLDERS_DICT[args.center]))]
    settings = replace(SETTINGS, repeats=args.repeats)
    if args.counts_only and args.plots_only:
        parser.error("Выберите один режим: --counts-only или --plots-only")
    if args.counts_only:
        _, errors = count_only(subjects, args.output_dir, settings)
    else:
        _, errors = run(subjects, args.output_dir, settings, args.plots_only)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
