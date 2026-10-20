"""Запуск отдельного исследования SNR без изменения основного VEP-анализа."""

import argparse
from dataclasses import asdict, replace
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy

from config import (
    BASE_DATA_DIR, CONTRASTS, DATA_FOLDERS_DICT, DEFAULT_COMPONENT, DIRECTIONS,
    FILE_NAMES, SAVE_DIR, SUBJECT_COMPONENTS, SUBJECT_PEAK_WINDOW_OVERRIDES,
)
from contrasts import load_subject_contrasts
from data_loading import person_process
from snr_analysis.analysis import (
    add_comparisons, candidates, cross_validate, evaluate_cells, fit_model,
)
from snr_analysis.events import make_pairs
from snr_analysis.plots import plot_center, plot_subject
from snr_analysis.settings import SETTINGS, SUBJECTS


class RawWriter:
    def __init__(self, path):
        self.stream = gzip.open(path, "wt", encoding="utf-8", newline="")
        self.writer = None

    def __call__(self, row, first, second):
        row = {**row, "half_a_pair_ids": ";".join(map(str, first)),
               "half_b_pair_ids": ";".join(map(str, second))}
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerow(row)

    def close(self):
        self.stream.close()


def counts_table(epochs, pairs):
    rows = []
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            meta = epochs.metadata
            cell = pairs[(pairs.direction == direction) & (pairs.dE_nominal == nominal)]
            accepted = int(((meta.direction == direction) & (meta.dE == nominal)).sum())
            rows.append({"direction": direction, "dE_nominal": nominal, "accepted_epochs": accepted,
                         "paired_epochs": 2 * len(cell), "excluded_unpaired_epochs": accepted - 2 * len(cell),
                         "max_balanced_n": 4 * (len(cell) // 2)})
    return pd.DataFrame(rows)


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def analyze_subject(center, person_index, output_root, settings):
    recording = DATA_FOLDERS_DICT[center][person_index]
    source_dir = BASE_DATA_DIR / f"center_{center}" / recording
    for name in (FILE_NAMES["EEG"], FILE_NAMES["timestamps"]):
        if not (source_dir / name).is_file():
            raise FileNotFoundError(f"Нет файла {source_dir / name}")
    contrasts = load_subject_contrasts(center, recording)
    folder = Path(output_root) / f"{center}_center" / "snr" / recording
    folder.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SNR: center {center} / {recording} ===", flush=True)
    epochs = person_process(center, recording, include_event_details=True)
    json_path = source_dir / FILE_NAMES["timestamps"]
    json_events = json.loads(json_path.read_text(encoding="utf-8"))
    pairs, audit = make_pairs(epochs, json_events)
    pairs.to_csv(folder / "pairs.csv", index=False)
    audit.to_csv(folder / "event_audit.csv", index=False)
    counts_table(epochs, pairs).to_csv(folder / "epoch_counts.csv", index=False)
    if pairs.empty:
        raise ValueError(f"{recording}: нет проверенных Reference–Test пар; см. event_audit.csv")
    metadata = {
        "status": "running",
        "center": center, "recording": recording, "settings": asdict(settings),
        "versions": {"python": sys.version, "mne": mne.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "source_json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "bdf": {"path": str(source_dir / FILE_NAMES["EEG"]),
                "size_bytes": (source_dir / FILE_NAMES["EEG"]).stat().st_size},
        "accepted_epochs": len(epochs), "complete_pairs": len(pairs),
        "notes": ["N counts epochs per condition; each pair contains Reference and Test.",
                  "Fixed-filter curves use the full recording for training and are conditional estimates.",
                  "Negative signal estimates are retained; dB is missing when signal is unresolved.",
                  "Intervals across resamples are not population confidence intervals.",
                  "Shape and peak errors use the full evaluation ERP, which includes its subsets.",
                  "Candidate usable epochs exclude temporal guards, rejected epochs and pauses.",
                  "The JSON block field is not used as an independent acquisition block."],
        "models": [],
    }
    writer = RawWriter(folder / "repetitions.csv.gz")
    rows, examples = [], []
    try:
        weights, template, component = fit_model(
            epochs, settings, SUBJECT_COMPONENTS.get((center, person_index), DEFAULT_COMPONENT),
            SUBJECT_PEAK_WINDOW_OVERRIDES.get((center, person_index)))
        metadata["models"].append({"stage": "fixed_filter", "weights": weights.tolist(),
                                   "component": component, "training_epochs_total": len(epochs),
                                   "peak_template": vars(template) if template else None})
        context = {"center": center, "recording": recording, "stage": "fixed_filter", "fold": "full",
                   "model_repeat": 0, "train_n": 0, "training_epochs_total": len(epochs), "component": component}
        print(f"  Полная модель, {len(pairs)} пар; случайные и хронологические наборы", flush=True)
        rows, examples = evaluate_cells(
            epochs.get_data(), pairs, weights, template, weights, template, epochs.times * 1000.,
            contrasts, context, settings, settings.repeats, writer, ("random", "first", "last"))
        if settings.cv_enabled:
            rows.extend(cross_validate(epochs, pairs, contrasts, {"center": center, "recording": recording},
                                       settings, writer, metadata["models"]))
        metadata["status"] = "calculated"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        writer.close()
        write_report(folder / "run_metadata.json", metadata)
    if not rows:
        raise ValueError(f"{recording}: для SNR нужны минимум две полные пары на условие")
    summary = add_comparisons(pd.DataFrame(rows), settings)
    summary.to_csv(folder / "summary.csv", index=False)
    candidates(summary, settings).to_csv(folder / "candidates.csv", index=False)
    plot_subject(summary, examples, folder, settings)
    metadata["status"] = "complete"
    write_report(folder / "run_metadata.json", metadata)
    print(f"  Сохранено: {folder}", flush=True)
    return summary


def run(subjects=SUBJECTS, output_root=SAVE_DIR, settings=SETTINGS):
    settings.validate()
    summaries, errors = [], []
    for center, person_index in subjects:
        try:
            summaries.append(analyze_subject(center, person_index, output_root, settings))
        except (FileNotFoundError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            message = {"center": center, "person_index": person_index, "error": str(error)}
            errors.append(message)
            print(f"  ОШИБКА: {error}", flush=True)
    for center in sorted({c for c, _ in subjects}):
        folder = Path(output_root) / f"{center}_center" / "snr"
        folder.mkdir(parents=True, exist_ok=True)
        write_report(folder / "run_errors.json", [e for e in errors if e["center"] == center])
        frames = [frame for frame in summaries if int(frame.center.iloc[0]) == center]
        if frames:
            frame = pd.concat(frames, ignore_index=True)
            frame.to_csv(folder / "all_subjects_summary.csv", index=False)
            candidates(frame, settings).to_csv(folder / "candidates.csv", index=False)
            plot_center(frame, folder, settings)
    plt.close("all")
    return summaries, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=SETTINGS.repeats)
    parser.add_argument("--cv-resamples", type=int, default=SETTINGS.cv_resamples)
    parser.add_argument("--cv-model-repeats", type=int, default=SETTINGS.cv_model_repeats)
    parser.add_argument("--skip-cv", action="store_true", help="Только условная диагностика усреднения")
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT),
                        help="Обработать все записи выбранного центра вместо списка SUBJECTS")
    parser.add_argument("--output-dir", type=Path, default=Path(SAVE_DIR))
    parser.add_argument("--plots-only", action="store_true",
                        help="Перестроить графики из готовых таблиц без расчёта SNR и чтения BDF")
    args = parser.parse_args()
    settings = replace(SETTINGS, repeats=args.repeats, cv_resamples=args.cv_resamples,
                       cv_model_repeats=args.cv_model_repeats, cv_enabled=not args.skip_cv)
    subjects = SUBJECTS if args.center is None else [
        (args.center, i) for i in range(len(DATA_FOLDERS_DICT[args.center]))]
    if args.plots_only:
        for center in sorted({c for c, _ in subjects}):
            folder = args.output_dir / f"{center}_center" / "snr"
            path = folder / "all_subjects_summary.csv"
            if not path.is_file():
                raise SystemExit(f"Нет готовой таблицы {path}. Сначала завершите расчёт этого центра.")
            frame = pd.read_csv(path)
            for recording, person in frame.groupby("recording"):
                plot_subject(person, [], folder / recording, settings)
            plot_center(frame, folder, settings)
            print(f"Графики обновлены: {folder}", flush=True)
        return
    _, errors = run(subjects, output_root=args.output_dir, settings=settings)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
