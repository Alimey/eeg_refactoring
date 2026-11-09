"""Отдельный анализ точности подсчёта стимулов; BDF не требуется."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from counting_accuracy import settings as cfg
from counting_accuracy.analysis import analyze_answers, load_answers
from counting_accuracy.plots import plot_subject, plot_summary, plot_error_distribution


def run(subjects, data_dir, output_dir):
    summaries, errors = [], []
    subjects = list(dict.fromkeys(tuple(item) for item in subjects))
    if not subjects:
        raise ValueError("Не выбраны испытуемые")
    for center, index in subjects:
        recordings = config.DATA_FOLDERS_DICT.get(center, [])
        if not 0 <= index < len(recordings):
            raise ValueError(f"Нет записи ({center}, {index}) в DATA_FOLDERS_DICT")
        recording = recordings[index]
        source = Path(data_dir) / f"center_{center}" / recording / "answers.json"
        folder = Path(output_dir) / f"{center}_center" / recording
        folder.mkdir(parents=True, exist_ok=True)
        try:
            table, summary = load_answers(source)
        except (OSError, ValueError) as error:
            table, summary = analyze_answers([])
            summary.update(status="input_error", error_message=str(error))
            errors.append(f"{center}/{recording}: {error}")
        summary.update(center=center, recording=recording, source=str(source))
        summaries.append(summary)
        table.to_csv(folder / "answers.csv", index=False)
        pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)
        fig = plot_subject(table, recording, center)
        fig.savefig(folder / "counting_errors.png", dpi=cfg.DPI)
        plt.close(fig)
        fig = plot_error_distribution(table, recording, center)
        fig.savefig(folder / "error_distribution_pct.png", dpi=cfg.DPI)
        plt.close(fig)
        print(f"Центр {center} / {recording}: {summary['n_correct']}/{summary['n_scored']}, "
              f"K близости={summary['trust_coefficient']:.3f}, "
              f"точные={100 * summary['exact_accuracy']:.1f}%; {summary['status']}", flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(Path(output_dir) / "summary.csv", index=False)
    for center, part in summary.groupby("center", sort=False):
        folder = Path(output_dir) / f"{center}_center"
        part.to_csv(folder / "summary.csv", index=False)
        fig = plot_summary(part, center)
        fig.savefig(folder / "counting_accuracy.png", dpi=cfg.DPI)
        plt.close(fig)
    for error in errors:
        print(f"ОШИБКА: {error}", flush=True)
    print(f"Результаты: {output_dir}", flush=True)
    return summary, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Все записи из DATA_FOLDERS_DICT обоих центров")
    parser.add_argument("--output-dir", type=Path, default=cfg.RESULTS_DIR)
    args = parser.parse_args()
    subjects = ([(c, i) for c, names in config.DATA_FOLDERS_DICT.items() for i in range(len(names))]
                if args.all else (config.SUBJECTS if cfg.SUBJECTS is None else cfg.SUBJECTS))
    _, errors = run(subjects, config.BASE_DATA_DIR, args.output_dir)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
