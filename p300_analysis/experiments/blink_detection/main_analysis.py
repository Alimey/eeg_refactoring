"""Основной VEP-анализ после удаления эпох с морганием во всей эпохе."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_scope import configure_experiment, result_directory, transition_mode
from config import AMP_NORM, DATA_FOLDERS_DICT
from data_loading import person_process
from group_analysis import analyze_subject, normalize_amplitudes
from blink_detection import settings as cfg
from blink_detection.main import analyze_recording
from blink_detection.bad_channels import preprocessing


def exclude_blink_epochs(epochs, table):
    """Удаляет blink_epoch; проверяет соответствие таблицы конкретным эпохам."""
    if len(epochs) != len(table) or not np.array_equal(
            epochs.metadata.eeg_time_ms.to_numpy(), table.eeg_time_ms.to_numpy()):
        raise ValueError("Таблица морганий не соответствует эпохам анализа")
    if table.blink_epoch.isna().any() or not table.blink_epoch.isin([True, False]).all():
        raise ValueError("blink_epoch должен содержать только логические флаги")
    keep = ~table.blink_epoch.to_numpy(dtype=bool)
    if not keep.any():
        raise ValueError("После исключения морганий не осталось эпох")
    return epochs[keep]


def collect_clean_results(subjects, output_root, snippets=False):
    results, diagnostics, topographies, summaries = [], [], [], []
    for center, index in subjects:
        recording = DATA_FOLDERS_DICT[center][index]
        folder = result_directory(output_root, int(center)) / recording
        options = {}
        if cfg.INTERPOLATE_BAD_CHANNELS:
            options['raw_preprocess'] = preprocessing(center, recording, folder)
        epochs = person_process(center, recording, include_event_details=True, **options)
        summary = analyze_recording(center, recording, output_root, snippets=snippets, epochs=epochs)
        folder = result_directory(output_root, int(center)) / recording
        table = pd.read_csv(folder / "epochs.csv", float_precision="round_trip")
        clean = exclude_blink_epochs(epochs, table)
        table.loc[table.blink_epoch].to_csv(folder / "excluded_epochs.csv", index=False)
        table.loc[~table.blink_epoch].to_csv(folder / "retained_epochs.csv", index=False)
        summary.update(epochs_retained=len(clean), epochs_excluded=len(epochs) - len(clean),
                       exclusion_criterion="blink_epoch")
        summary['channel_interpolation_enabled'] = cfg.INTERPOLATE_BAD_CHANNELS
        if cfg.INTERPOLATE_BAD_CHANNELS:
            report = pd.read_csv(folder / 'bad_channels.csv')
            summary['interpolated_channels'] = ';'.join(report.loc[report.interpolated, 'channel'])
        print(f"  Основной анализ: оставлено {len(clean)}/{len(epochs)} эпох", flush=True)
        result, diagnostic, topography = analyze_subject(center, recording, index, epochs=clean)
        results.append(result)
        diagnostics.append(diagnostic)
        topographies.append(topography)
        summaries.append(summary)
    return results, diagnostics, topographies, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cfg.ANALYSIS_RESULTS_DIR)
    parser.add_argument("--snippets", action="store_true", help="Также сохранить кадры морганий")
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    results, diagnostics, topographies, summaries = collect_clean_results(
        subjects, args.output_dir, snippets=args.snippets)
    normalize_amplitudes(results, AMP_NORM)
    for center in sorted({row["center"] for row in summaries}):
        folder = result_directory(args.output_dir, int(center))
        pd.DataFrame([row for row in summaries if row["center"] == center]).to_csv(
            folder / "summary.csv", index=False)
        rows = [dict(recording=rec["label"], transition_mode=transition_mode(),
                     component=rec["component"], direction=d, nominal_dE=c,
                     contrast=rec["contrast"][(d, c)], epoch_count=count,
                     p100_amplitude=rec["amp"][(d, c)], n145_amplitude=rec["neg_amp"][(d, c)],
                     amplitude_normalization=str(AMP_NORM))
                for rec in results if rec["center"] == center
                for (d, c), count in rec["epoch_counts"].items()]
        pd.DataFrame(rows).to_csv(folder / "subject_values.csv", index=False)
    # Отдельный процесс запуска: маршрутизируем все стандартные графики локально.
    import plotting
    plotting.SAVE_DIR = str(args.output_dir)
    plotting.SAVE_FIG = True
    plotting.SUBJECTS = subjects
    plotting.plot_results(results, diagnostics, topographies)
    plt.close("all")


if __name__ == "__main__":
    main()
