"""Индивидуальные графики SNR от числа усреднённых эпох."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from config import DATA_FOLDERS_DICT, SAVE_DIR
from contrasts import load_subject_contrasts
from data_loading import person_process
from snr_analysis.analysis import analyze
from snr_analysis.plots import plot_subject
from snr_analysis.settings import SETTINGS, SUBJECTS


def analyze_subject(center, person_index, output_root, settings):
    recording = DATA_FOLDERS_DICT[center][person_index]
    folder = Path(output_root) / f"{center}_center" / "snr" / recording
    contrasts = load_subject_contrasts(center, recording)
    print(f"\n=== SNR: center {center} / {recording} ===", flush=True)
    print("  Загрузка и предобработка записи", flush=True)
    epochs = person_process(center, recording)
    summary = analyze(epochs, center, person_index, recording, contrasts, settings)
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "summary.csv", index=False)
    plot_subject(summary, folder, settings)
    print(f"  Сохранено: {folder}", flush=True)
    return summary


def run(subjects=SUBJECTS, output_root=SAVE_DIR, settings=SETTINGS, plots_only=False):
    settings.validate()
    summaries, errors = [], []
    for center, person_index in subjects:
        recording = DATA_FOLDERS_DICT[center][person_index]
        try:
            if plots_only:
                folder = Path(output_root) / f"{center}_center" / "snr" / recording
                summary = pd.read_csv(folder / "summary.csv")
                plot_subject(summary, folder, settings)
                print(f"График обновлён: {folder}", flush=True)
            else:
                summary = analyze_subject(center, person_index, output_root, settings)
            summaries.append(summary)
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"center {center} / {recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    return summaries, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--repeats", type=int, default=SETTINGS.repeats)
    parser.add_argument("--output-dir", type=Path, default=Path(SAVE_DIR))
    parser.add_argument("--plots-only", action="store_true", help="Обновить графики из готовых summary.csv")
    args = parser.parse_args()
    subjects = SUBJECTS if args.center is None else [
        (args.center, i) for i in range(len(DATA_FOLDERS_DICT[args.center]))]
    _, errors = run(subjects, args.output_dir, replace(SETTINGS, repeats=args.repeats), args.plots_only)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
