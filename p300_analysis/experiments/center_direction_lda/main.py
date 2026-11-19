"""Обучает LDA по нормализованным амплитудам всех людей выбранного центра."""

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
from center_direction_lda import settings
from center_direction_lda.analysis import FEATURES, condition_batches, subject_points, train_center


def run(center, recordings, transition, output_dir):
    tables, diagnostics = [], {}
    for recording in recordings:
        print(f"Центр {center}, запись {recording}", flush=True)
        try:
            points, info = subject_points(person_process(center, recording, transition=transition), recording)
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"{recording}: {error}") from error
        tables.append(points)
        diagnostics[recording] = info

    points = pd.concat(tables, ignore_index=True)
    model, predictions, matrix, metrics = train_center(points)
    metrics.update(center=center, transition=transition, features=FEATURES, subjects=diagnostics)
    folder = output_dir / f"center_{center}" / transition
    folder.mkdir(parents=True, exist_ok=True)
    points.assign(held_out_prediction=predictions).to_csv(folder / "points.csv", index=False)
    matrix.to_csv(folder / "confusion_matrix.csv")
    (folder / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    dump(dict(model=model, features=FEATURES), folder / "model.joblib")
    print(f"Обучено на {len(points)} точках. Accuracy по удержанным людям: {metrics['held_out_accuracy']:.2%}")
    print(f"Результаты: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, required=True, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--transition", choices=TRANSITION_TITLES, default=settings.EPOCH_TRANSITION)
    parser.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    parser.add_argument("--check-timestamps", action="store_true", help="Посчитать полные десятки по JSON без ЭЭГ")
    args = parser.parse_args()
    recordings = DATA_FOLDERS_DICT[args.center]
    root = BASE_DATA_DIR / f"center_{args.center}"
    try:
        if args.check_timestamps:
            transitions = selected_transitions(args.transition)
            for recording in recordings:
                source = root / recording / FILE_NAMES["timestamps"]
                events, _ = filter_bad_json_events(json.loads(source.read_text(encoding="utf-8")))
                metadata = pd.DataFrame([event for event in events if event["transition"] in transitions],
                                        columns=["direction", "dE"])
                batches, _ = condition_batches(metadata)
                print(f"{recording}: {batches.shape[0]} точек, "
                      f"{batches.shape[1]} десяток на сочетание")
            return
        missing = [recording for recording in recordings if not (root / recording / FILE_NAMES["EEG"]).is_file()]
        if missing:
            raise ValueError(f"В {root} отсутствует {FILE_NAMES['EEG']} для записей: {', '.join(missing)}.")
        run(args.center, recordings, args.transition, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
