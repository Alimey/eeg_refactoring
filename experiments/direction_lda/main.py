"""Обучает LDA по амплитудам и латентностям пиков всех людей обоих центров."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joblib import dump
import pandas as pd

from analysis_scope import TRANSITION_TITLES, selected_transitions
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from event_filtering import filter_bad_json_events
from direction_lda import settings
from direction_lda.analysis import FEATURES, MISSING_VALUE, condition_batches, subject_points, train_model


def run(recordings, transition, output_dir):
    tables, diagnostics = [], {}
    for center, recording in recordings:
        print(f"Центр {center}, запись {recording}", flush=True)
        try:
            points, info = subject_points(person_process(center, recording, transition=transition), center, recording)
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"Центр {center}, запись {recording}: {error}") from error
        tables.append(points)
        diagnostics[f"center_{center}/{recording}"] = info

    points = pd.concat(tables, ignore_index=True)
    model, predictions, matrix, metrics = train_model(points)
    centers = sorted({center for center, _ in recordings})
    metrics.update(centers=centers, transition=transition, features=FEATURES,
                   missing_value=MISSING_VALUE, subjects=diagnostics)
    scope = f"center_{centers[0]}" if len(centers) == 1 else "all_centers"
    folder = output_dir / scope / transition
    folder.mkdir(parents=True, exist_ok=True)
    points.assign(held_out_prediction=predictions).to_csv(folder / "points.csv", index=False)
    matrix.to_csv(folder / "confusion_matrix.csv")
    (folder / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    dump(dict(model=model, features=FEATURES, missing_value=MISSING_VALUE), folder / "model.joblib")
    print(f"Обучено на {len(points)} точках. Accuracy по удержанным людям: {metrics['held_out_accuracy']:.2%}")
    print(f"Результаты: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT),
                        help="Ограничить одним центром; по умолчанию используются оба")
    parser.add_argument("--transition", choices=TRANSITION_TITLES, default=settings.EPOCH_TRANSITION)
    parser.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    parser.add_argument("--check-timestamps", action="store_true", help="Посчитать полные десятки по JSON без ЭЭГ")
    args = parser.parse_args()
    centers = sorted(DATA_FOLDERS_DICT) if args.center is None else [args.center]
    recordings = [(center, recording) for center in centers for recording in DATA_FOLDERS_DICT[center]]
    try:
        if args.check_timestamps:
            transitions = selected_transitions(args.transition)
            for center, recording in recordings:
                source = BASE_DATA_DIR / f"center_{center}" / recording / FILE_NAMES["timestamps"]
                events, _ = filter_bad_json_events(json.loads(source.read_text(encoding="utf-8")))
                metadata = pd.DataFrame([event for event in events if event["transition"] in transitions],
                                        columns=["direction", "dE"])
                batches, _ = condition_batches(metadata)
                print(f"Центр {center}, {recording}: {batches.shape[0]} точек, "
                      f"{batches.shape[1]} десяток на сочетание")
            return
        eeg_name = FILE_NAMES["EEG"]
        missing = [f"center_{center}/{recording}/{eeg_name}" for center, recording in recordings
                   if not (BASE_DATA_DIR / f"center_{center}" / recording / eeg_name).is_file()]
        if missing:
            raise ValueError(f"Отсутствуют файлы ЭЭГ в {BASE_DATA_DIR}: {', '.join(missing)}.")
        run(recordings, args.transition, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
