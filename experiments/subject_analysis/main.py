"""Индивидуальные графики P100/N145 от контраста и диагностика xDAWN."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AMP_COLOR, AMP_NORM, CONTRASTS, DATA_FOLDERS_DICT, DIRECTIONS, NEG_COLOR
from component_selection import remove_latency_figures
from analysis_scope import configure_experiment, result_directory, transition_title, transition_mode
from group_analysis import analyze_subject, normalize_amplitudes, subject_contrast, subject_value
from subject_analysis import settings as cfg
from subject_analysis.settings import DPI, RESULTS_DIR
from subject_analysis.cells import cell_diagnostics, plot_cell_waveforms
from data_loading import person_process
from plotting import (apply_plot_style, plot_group_measure, plot_peak_diagnostics,
                      plot_topographies, save_component_diagnostics)



def save_subject(result, diagnostic, topography, output_root, normalization=AMP_NORM, epochs=None):
    folder = result_directory(output_root, int(result["center"])) / result["label"]
    folder.mkdir(parents=True, exist_ok=True)
    remove_latency_figures(folder)
    normalized = deepcopy(result)
    normalize_amplitudes([normalized], normalization)
    rows = []
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            key = direction, nominal
            rows.append(dict(direction=direction, nominal_dE=nominal, dE=result["contrast"][key],
                             n_epochs=result["epoch_counts"][key], component=result["component"],
                             p100_uv=result["amp"][key], n145_uv=result["neg_amp"][key],
                             p100_plot=normalized["amp"][key], n145_plot=normalized["neg_amp"][key],
                             normalization=str(normalization), transition_mode=transition_mode()))
    pd.DataFrame(rows).to_csv(folder / "amplitudes.csv", index=False)
    pooled = []
    for field in ("amp", "neg_amp"):
        for nominal in CONTRASTS:
            pooled.append(dict(peak="P100" if field == "amp" else "N145", nominal_dE=nominal,
                               dE=subject_contrast(result, field, None, nominal),
                               amplitude_uv=subject_value(result, field, None, nominal),
                               amplitude_plot=subject_value(normalized, field, None, nominal),
                               n_directions=sum(np.isfinite(result[field][(d, nominal)]) for d in DIRECTIONS),
                               normalization=str(normalization), transition_mode=transition_mode()))
    pd.DataFrame(pooled).to_csv(folder / "amplitudes_pooled.csv", index=False)
    apply_plot_style()
    ylabel = "xDAWN amplitude (µV)" if normalization is None else "Normalized amplitude"
    title = f"Испытуемый от {result['label']}\nцентр {result['center']} · xDAWN {result['component']} · {transition_title()}"
    for field, peak, color in (("amp", "P100", AMP_COLOR), ("neg_amp", "N145", NEG_COLOR)):
        for panels, suffix in ((None, "by_direction"), ([None], "pooled")):
            fig = plot_group_measure([normalized], field, ylabel, f"{peak} · {title}",
                                     color, "Амплитуда", panels=panels, individual=True)
            fig.savefig(folder / f"{peak.lower()}_amplitude_{suffix}.png", dpi=DPI)
            plt.close(fig)
    with plt.rc_context({"xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 10}):
        fig = plot_peak_diagnostics([diagnostic], annotate_peaks=True)
        fig.savefig(folder / "peak_search_windows.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        fig = plot_topographies([topography])
        fig.savefig(folder / "xdawn_topography.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
    save_component_diagnostics(diagnostic, folder)
    if epochs is not None:
        cells, waves = cell_diagnostics(epochs, diagnostic, result["contrast"])
        cells.to_csv(folder / "cells.csv", index=False)
        fig = plot_cell_waveforms(cells, waves, diagnostic, title)
        fig.savefig(folder / "cell_waveforms.png", dpi=DPI)
        plt.close(fig)
        flagged = cells[cells.p100_suspicious | cells.n145_suspicious]
        for row in flagged.itertuples():
            print(f"  Проверить ячейку {row.direction}, dE {row.dE:.1f}: "
                  f"P100 {row.p100_uv:.2f} мкВ (z = {row.p100_z:+.1f}), "
                  f"N145 {row.n145_uv:.2f} мкВ (z = {row.n145_z:+.1f}), эпох {row.n_epochs}", flush=True)
    print(f"Результаты испытуемого: {folder}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT),
                        help="Все записи центра; без аргумента — SUBJECTS из settings.py")
    parser.add_argument("--recording", help="Имя папки записи выбранного центра")
    parser.add_argument("--output-dir", type=Path, default=Path(RESULTS_DIR))
    parser.add_argument("--raw-amplitudes", action="store_true", help="Амплитуды без нормировки на графиках")
    args = parser.parse_args()
    if args.recording and (args.recording in (".", "..") or "/" in args.recording or "\\" in args.recording):
        parser.error("--recording должен быть именем папки, например 2026_08_06_1")
    if args.recording and args.center is None:
        parser.error("--recording требует --center")
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    if args.center is None:
        recordings = [(center, DATA_FOLDERS_DICT[center][index]) for center, index in subjects]
    else:
        names = [args.recording] if args.recording else DATA_FOLDERS_DICT[args.center]
        recordings = [(args.center, name) for name in names]
    errors = []
    for center, recording in recordings:
        try:
            epochs = person_process(center, recording)
            result, diagnostic, topography = analyze_subject(center, recording, epochs=epochs)
            save_subject(result, diagnostic, topography, args.output_dir,
                         normalization=None if args.raw_amplitudes else AMP_NORM, epochs=epochs)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"{recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
