"""Классификация четырёх цветовых направлений по отдельным эпохам одного человека."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from analysis_scope import TRANSITION_TITLES, selected_transitions
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from event_filtering import filter_bad_json_events
from direction_lda import settings
from direction_lda.analysis import FEATURES, classify, peak_features, split_epochs


def run(epochs, output_dir, center, recording, transition, per_condition, seed):
    train, test, counts = split_epochs(epochs.metadata, per_condition, seed)
    used_per_condition = int((counts.train + counts.test).iloc[0])
    folder = output_dir / f"center_{center}" / recording / transition / f"n{used_per_condition}_seed{seed}"
    # Оставляем фон и интервал всех пиков с запасом для сглаживания.
    epochs.crop(tmax=(settings.LATE_PEAK_WINDOW_MS[1] + 30) / 1000)
    train_features, test_features, peak_info = peak_features(epochs, train, test)
    y_train = epochs.metadata.iloc[train]["direction"]
    y_test = epochs.metadata.iloc[test]["direction"]
    predictions, confusion, metrics = classify(train_features, test_features, y_train, y_test)
    metrics.update(center=center, recording=recording, transition=transition, seed=seed,
                   epochs_per_condition=used_per_condition, epochs_per_condition_limit=per_condition,
                   peaks=peak_info,
                   lda=dict(solver="lsqr", shrinkage="auto"))

    tables = []
    for name, indices, values in (("train", train, train_features), ("test", test, test_features)):
        table = epochs.metadata.iloc[indices].reset_index(drop=True)
        table = table.join(pd.DataFrame(values, columns=FEATURES))
        table["split"] = name
        table["predicted_direction"] = predictions if name == "test" else None
        tables.append(table)

    folder.mkdir(parents=True, exist_ok=True)
    counts.to_csv(folder / "counts.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(folder / "epochs.csv", index=False)
    confusion.to_csv(folder / "confusion_matrix.csv")
    (folder / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Эпох на условие: {used_per_condition}. Train {len(train)}, test {len(test)}, accuracy {metrics['accuracy']:.2%}")
    print(f"Результаты: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, required=True, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--recording", required=True, help="Имя папки записи, например 2026_08_11")
    parser.add_argument("--transition", choices=TRANSITION_TITLES, default=settings.EPOCH_TRANSITION)
    parser.add_argument("--epochs-per-condition", type=int, default=settings.EPOCHS_PER_CONDITION,
                        help="Верхний предел эпох на условие; по умолчанию общий доступный максимум")
    parser.add_argument("--seed", type=int, default=settings.SEED)
    parser.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    parser.add_argument("--check-timestamps", action="store_true",
                        help="Проверить достаточность событий JSON без загрузки ЭЭГ")
    args = parser.parse_args()
    if args.recording in (".", "..") or "/" in args.recording or "\\" in args.recording:
        parser.error("--recording должен быть именем папки.")
    try:
        if args.check_timestamps:
            source = BASE_DATA_DIR / f"center_{args.center}" / args.recording / FILE_NAMES["timestamps"]
            events, _ = filter_bad_json_events(json.loads(source.read_text(encoding="utf-8")))
            transitions = selected_transitions(args.transition)
            metadata = pd.DataFrame([event for event in events if event["transition"] in transitions],
                                    columns=["direction", "dE", "test_json_index"])
            _, _, counts = split_epochs(metadata, args.epochs_per_condition, args.seed)
            print(counts.to_string(index=False))
            return
        epochs = person_process(args.center, args.recording, include_event_details=True,
                                transition=args.transition)
        run(epochs, args.output_dir, args.center, args.recording, args.transition, args.epochs_per_condition, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
