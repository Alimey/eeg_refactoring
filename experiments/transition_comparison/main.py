"""Сравнение VEP при переходах Reference → Test и Test → Reference."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis_scope import configure_experiment
from config import DATA_FOLDERS_DICT
from data_loading import person_process
from transition_comparison import settings as cfg
from transition_comparison.analysis import VIEWS, group_waves, peak_table, subject_waves
from transition_comparison.plots import VIEW_TITLES, plot_grid


def center_folder(subjects):
    centers = {int(center) for center, _ in subjects}
    return f"{next(iter(centers))}_center" if len(centers) == 1 else "combined_centers"


def output_folder(root, subjects, training=cfg.XDAWN_TRAINING):
    return Path(root) / center_folder(subjects) / f"xdawn_{training}"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.DPI)
    plt.close(fig)
    print(f"сохранено: {path}", flush=True)


def save_results(entries, folder):
    """entries: [(подпись записи, результат subject_waves)]."""
    folder = Path(folder)
    views = VIEWS if cfg.BY_DIRECTION else ("all",)
    rows = []
    for label, entry in entries:
        rows += peak_table(label, entry, "uV")
        if cfg.BY_DIRECTION:
            fig = plot_grid([(entry, view, VIEW_TITLES[view]) for view in views],
                            f"{label} · xDAWN {entry['component']}", "Амплитуда xDAWN, мкВ")
            save(fig, folder / label / "transitions_by_direction.png")
    fig = plot_grid([(entry, "all", f"{label} · xDAWN {entry['component']}") for label, entry in entries],
                    "Испытуемые: все направления", "Амплитуда xDAWN, мкВ")
    save(fig, folder / "subjects_overview.png")
    pd.DataFrame(rows).to_csv(folder / "peaks.csv", index=False)
    if len(entries) > 1:
        group = group_waves([entry for _, entry in entries], cfg.NORMALIZE_GROUP)
        unit = "normalized" if cfg.NORMALIZE_GROUP else "uV"
        ylabel = "Доля размаха ответа человека" if cfg.NORMALIZE_GROUP else "Амплитуда xDAWN, мкВ"
        fig = plot_grid([(group, view, VIEW_TITLES[view]) for view in views],
                        f"Среднее по {len(entries)} испытуемым ± SEM", ylabel, count_label="людей")
        save(fig, folder / "group_mean.png")
        pd.DataFrame(peak_table("group", group, unit)).to_csv(folder / "group_peaks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.RESULTS_DIR))
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, "both")
    print(f"xDAWN обучается на переходах: {cfg.XDAWN_TRAINING}", flush=True)
    entries, errors = [], []
    for center, index in subjects:
        recording = DATA_FOLDERS_DICT[center][index]
        print(f"\n=== center {center} / {recording} ===", flush=True)
        try:
            epochs = person_process(center, recording, transition="both")
            entries.append((recording, subject_waves(epochs, (center, index))))
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"{recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    if entries:
        save_results(entries, output_folder(args.output_dir, subjects))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
