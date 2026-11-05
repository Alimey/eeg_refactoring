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

from config import AMP_COLOR, AMP_NORM, CONTRAST_AXES, CONTRASTS, DATA_FOLDERS_DICT, DIRECTIONS, NEG_COLOR, SAVE_DIR, SAVE_DPI
from component_selection import remove_latency_figures
from analysis_scope import result_directory, transition_title, transition_mode
from group_analysis import (analyze_subject, normalize_amplitudes, subject_contrast, subject_value,
                            with_contrast_axis)
from plotting import (apply_plot_style, plot_group_measure, plot_peak_diagnostics,
                      plot_topographies, save_component_diagnostics)


def save_subject(result, diagnostic, topography, output_root, normalization=AMP_NORM):
    folder = result_directory(output_root, int(result["center"])) / "subjects" / result["label"]
    folder.mkdir(parents=True, exist_ok=True)
    remove_latency_figures(folder)
    normalized = deepcopy(result)
    normalize_amplitudes([normalized], normalization)
    rows = []
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            key = direction, nominal
            rows.append(dict(direction=direction, nominal_dE=nominal, dE=result["contrast"][key],
                             **{f"x_{axis}": values[key] for axis, values in result["contrast_axes"].items()},
                             n_epochs=result["epoch_counts"][key], component=result["component"],
                             p100_uv=result["amp"][key], n145_uv=result["neg_amp"][key],
                             p100_plot=normalized["amp"][key], n145_plot=normalized["neg_amp"][key],
                             normalization=str(normalization), transition_mode=transition_mode()))
    pd.DataFrame(rows).to_csv(folder / "amplitudes.csv", index=False)
    pooled = []
    axis_results = [with_contrast_axis([result], axis)[0] for axis in CONTRAST_AXES]
    for field in ("amp", "neg_amp"):
        for nominal in CONTRASTS:
            pooled.append(dict(peak="P100" if field == "amp" else "N145", nominal_dE=nominal,
                               dE=subject_contrast(result, field, None, nominal),
                               **{f"x_{axis}": subject_contrast(axis_result, field, None, nominal)
                                  for axis, axis_result in zip(CONTRAST_AXES, axis_results)},
                               amplitude_uv=subject_value(result, field, None, nominal),
                               amplitude_plot=subject_value(normalized, field, None, nominal),
                               n_directions=sum(np.isfinite(result[field][(d, nominal)]) for d in DIRECTIONS),
                               normalization=str(normalization), transition_mode=transition_mode()))
    pd.DataFrame(pooled).to_csv(folder / "amplitudes_pooled.csv", index=False)
    apply_plot_style()
    ylabel = "xDAWN amplitude (µV)" if normalization is None else "Normalized amplitude"
    title = f"Испытуемый от {result['label']}\nцентр {result['center']} · xDAWN {result['component']} · {transition_title()}"
    for axis_key, axis in CONTRAST_AXES.items():
        axis_normalized = with_contrast_axis([normalized], axis_key)
        for field, peak, color in (("amp", "P100", AMP_COLOR), ("neg_amp", "N145", NEG_COLOR)):
            for panels, suffix in ((None, "by_direction"), ([None], "pooled")):
                fig = plot_group_measure(axis_normalized, field, ylabel, f"{peak} · {title}",
                                         color, "Амплитуда", panels=panels, individual=True,
                                         xlabel=axis["label"])
                fig.savefig(folder / f"{peak.lower()}_amplitude_{suffix}{axis['suffix']}.png",
                            dpi=SAVE_DPI)
                plt.close(fig)
    with plt.rc_context({"xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 10}):
        fig = plot_peak_diagnostics([diagnostic], annotate_peaks=True)
        fig.savefig(folder / "peak_search_windows.png", dpi=SAVE_DPI, bbox_inches="tight")
        plt.close(fig)
        fig = plot_topographies([topography])
        fig.savefig(folder / "xdawn_topography.png", dpi=SAVE_DPI, bbox_inches="tight")
        plt.close(fig)
    save_component_diagnostics(diagnostic, folder)
    print(f"Результаты испытуемого: {folder}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", required=True, type=int, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--recording", help="Имя папки записи; без аргумента — все записи выбранного центра")
    parser.add_argument("--output-dir", type=Path, default=Path(SAVE_DIR))
    parser.add_argument("--raw-amplitudes", action="store_true", help="Амплитуды без нормировки на графиках")
    args = parser.parse_args()
    if args.recording and (args.recording in (".", "..") or "/" in args.recording or "\\" in args.recording):
        parser.error("--recording должен быть именем папки, например 2026_08_06_1")
    recordings = [args.recording] if args.recording else DATA_FOLDERS_DICT[args.center]
    errors = []
    for recording in recordings:
        try:
            result, diagnostic, topography = analyze_subject(args.center, recording)
            save_subject(result, diagnostic, topography, args.output_dir,
                         normalization=None if args.raw_amplitudes else AMP_NORM)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"{recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
