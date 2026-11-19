"""Классификация четырёх цветовых направлений по средним из 10 эпох одного человека."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from analysis_scope import TRANSITION_TITLES, selected_transitions
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from event_filtering import filter_bad_json_events
from direction_lda import settings
from direction_lda.analysis import (
    EPOCHS_PER_AVERAGE, FEATURES, classify, make_batches, peak_features, split_epochs,
)


def run(epochs, output_dir, center, recording, transition, per_condition, seed):
    train, test, counts = split_epochs(epochs.metadata, per_condition, seed)
    train_batches = make_batches(epochs.metadata, train)
    test_batches = make_batches(epochs.metadata, test)
    used_per_condition = int((counts.train + counts.test).iloc[0])
    averages_per_condition = used_per_condition // EPOCHS_PER_AVERAGE
    folder = (output_dir / f"center_{center}" / recording / transition
              / f"n{used_per_condition}_avg{EPOCHS_PER_AVERAGE}_seed{seed}")
    # Оставляем фон и интервал всех пиков с запасом для сглаживания.
    epochs.crop(tmax=(settings.LATE_PEAK_WINDOW_MS[1] + 30) / 1000)
    train_features, test_features, peak_info = peak_features(epochs, train_batches, test_batches)
    y_train = epochs.metadata.iloc[train_batches[:, 0]]["direction"]
    y_test = epochs.metadata.iloc[test_batches[:, 0]]["direction"]
    predictions, confusion, metrics = classify(train_features, test_features, y_train, y_test)
    metrics.update(center=center, recording=recording, transition=transition, seed=seed,
                   epochs_per_condition=used_per_condition, epochs_per_condition_limit=per_condition,
                   epochs_per_average=EPOCHS_PER_AVERAGE, averages_per_condition=averages_per_condition,
                   n_train_epochs=len(train), n_test_epochs=len(test), peaks=peak_info,
                   lda=dict(solver="lsqr", shrinkage="auto"))

    average_tables, epoch_tables = [], []
    for name, batches, values in (("train", train_batches, train_features), ("test", test_batches, test_features)):
        batch_ids = [f"{name}_{i}" for i in range(1, len(batches) + 1)]
        average_table = epochs.metadata.iloc[batches[:, 0]][["direction", "dE"]].reset_index(drop=True)
        average_table = average_table.join(pd.DataFrame(values, columns=FEATURES))
        average_table["average_id"] = batch_ids
        average_table["split"] = name
        average_table["predicted_direction"] = predictions if name == "test" else None
        average_tables.append(average_table)

        epoch_table = epochs.metadata.iloc[batches.ravel()].copy()
        epoch_table["average_id"] = np.repeat(batch_ids, EPOCHS_PER_AVERAGE)
        epoch_table["split"] = name
        epoch_tables.append(epoch_table)

    folder.mkdir(parents=True, exist_ok=True)
    counts.to_csv(folder / "counts.csv", index=False)
    pd.concat(average_tables, ignore_index=True).to_csv(folder / "averages.csv", index=False)
    pd.concat(epoch_tables, ignore_index=True).to_csv(folder / "epochs.csv", index=False)
    confusion.to_csv(folder / "confusion_matrix.csv")
    (folder / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"На условие: {used_per_condition} эпох, {averages_per_condition} средних.")
    print(f"Train {len(train_batches)}, test {len(test_batches)}, accuracy {metrics['accuracy']:.2%}")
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
