"""Амплитуды P100 и N145 от контраста яркости и колбочкового контраста."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

from config import AMP_COLOR, AMP_NORM, CONTRASTS, DATA_FOLDERS_DICT, DIRECTIONS, NEG_COLOR, SUBJECTS
from analysis_scope import configure_experiment, result_directory, transition_mode, transition_title
from group_analysis import collect_subject_results, normalize_amplitudes
from plotting import apply_plot_style, plot_group_measure
from contrast_measures.measures import MEASURES, load_subject_measures, stimulus_luminance
from contrast_measures import settings as cfg
from contrast_measures.settings import DPI, LUMINANCE_FIGURE, LUMINANCE_TABLE, RESULTS_DIR
from contrast_measures.stimulus_plot import plot_luminance_vs_de

PEAKS = (("amp", "P100", AMP_COLOR), ("neg_amp", "N145", NEG_COLOR))


def center_folder(subjects=SUBJECTS):
    centers = {int(center) for center, _ in subjects}
    return f"{next(iter(centers))}_center" if len(centers) == 1 else "combined_centers"


def output_folder(root=RESULTS_DIR, subjects=SUBJECTS):
    """Папка графиков амплитуд: зависит от центров и режима переходов."""
    return result_directory(root, center_folder(subjects))


def save_stimulus_luminance(root=RESULTS_DIR, subjects=SUBJECTS):
    """График и таблица ΔY/Y от dE; от ЭЭГ и режима переходов не зависят."""
    folder = Path(root) / center_folder(subjects)
    folder.mkdir(parents=True, exist_ok=True)
    recordings = sorted({(int(c), DATA_FOLDERS_DICT[c][i]) for c, i in subjects})
    table = stimulus_luminance(recordings)
    table.to_csv(folder / LUMINANCE_TABLE, index=False)
    fig = plot_luminance_vs_de(table)
    path = folder / LUMINANCE_FIGURE
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def with_measure(results, key):
    """Копии результатов, у которых ось X ("contrast") — выбранная мера."""
    return [dict(rec, contrast=rec["measures"][key]) for rec in results]


def adjust_x_axes(fig, label):
    """Своя шкала X у каждой панели: диапазоны мер у направлений сильно различаются."""
    for ax in fig.axes:
        xs = np.concatenate([np.asarray(line.get_xdata(), float) for line in ax.get_lines()
                             if len(line.get_xdata()) and line.get_linestyle() != "--"])
        low, high = np.nanmin(xs), np.nanmax(xs)
        padding = max(0.08 * (high - low), 1e-3)
        ax.set_xlim(low - padding, high + padding)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.tick_params(axis="x", labelbottom=True)
    fig._supxlabel.set_text(label)


def amplitude_table(results):
    rows = []
    for rec in results:
        for direction in DIRECTIONS:
            for nominal in CONTRASTS:
                cell = direction, nominal
                rows.append(dict(recording=rec["label"], center=rec["center"], direction=direction,
                                 nominal_dE=nominal, dE=rec["contrast"][cell],
                                 **{key: rec["measures"][key][cell] for key in MEASURES},
                                 p100=rec["amp"][cell], n145=rec["neg_amp"][cell],
                                 normalization=str(AMP_NORM), transition_mode=transition_mode()))
    return pd.DataFrame(rows)


def plot_measures(results, folder):
    """Графики по направлениям и с объединёнными направлениями для каждой меры."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    apply_plot_style()
    ylabel = "Amplitude (µV)" if AMP_NORM is None else "Normalized amplitude"
    saved = []
    for key, measure in MEASURES.items():
        measure_results = with_measure(results, key)
        for field, peak, color in PEAKS:
            for panels, suffix in ((None, "by_direction"), ([None], "pooled")):
                fig = plot_group_measure(
                    measure_results, field, ylabel,
                    f"{peak} Amplitude — {len(results)} subjects\n{transition_title()}",
                    color, "Mean across subjects (±SD)", panels=panels,
                )
                adjust_x_axes(fig, measure["label"])
                path = folder / f"{peak.lower()}_amplitude_{suffix}_{measure['file']}.png"
                fig.savefig(path, dpi=DPI)
                plt.close(fig)
                saved.append(path)
    amplitude_table(results).to_csv(folder / "amplitudes.csv", index=False)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(RESULTS_DIR))
    parser.add_argument("--stimuli-only", action="store_true",
                        help="Только график изменения яркости от dE, без ЭЭГ")
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    print(f"сохранено: {save_stimulus_luminance(args.output_dir, subjects)}")
    if args.stimuli_only:
        return
    results, _, _ = collect_subject_results(subjects)
    for rec in results:
        rec["measures"] = load_subject_measures(rec["center"], rec["label"])
    normalize_amplitudes(results, AMP_NORM)
    folder = output_folder(args.output_dir, subjects)
    for path in plot_measures(results, folder):
        print(f"сохранено: {path}")
    print(f"Таблица: {folder / 'amplitudes.csv'}")


if __name__ == "__main__":
    main()
