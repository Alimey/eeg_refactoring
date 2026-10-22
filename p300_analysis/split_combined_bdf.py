"""Разделение общего BDF на записи отдельных экспериментов по timestamps.json."""

import argparse
import json
import re
import shutil
from pathlib import Path

import mne
import numpy as np

from event_alignment import match_event_times


STIM_TYPES = {"Reference", "Test"}
DEFAULT_TRIGGER = r"In\ 8"


def _segment_spec(value):
    try:
        destination, json_path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Ожидается CENTER/RECORDING=PATH_TO_TIMESTAMPS_JSON"
        ) from error
    if not re.fullmatch(r"center_\d+/[^/\\]+", destination):
        raise argparse.ArgumentTypeError(
            "Назначение должно иметь вид center_<номер>/<имя_записи>"
        )
    return destination, Path(json_path)


def _json_stimulus_times(path):
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    times = [record["timestamp"] for record in records if record.get("type") in STIM_TYPES]
    if len(times) < 3:
        raise ValueError(f"В {path} найдено меньше трёх стимульных событий.")
    return np.asarray(times, dtype=float)


def _trigger_times(raw, description):
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    if description not in event_id:
        available = ", ".join(sorted(event_id)) or "нет аннотаций"
        raise ValueError(
            f"Аннотация {description!r} отсутствует. Доступны: {available}."
        )
    samples = events[events[:, 2] == event_id[description], 0]
    return (samples - raw.first_samp) / raw.info["sfreq"]


def _include_adjacent_triggers(first, last, trigger_times, maximum_gap):
    while first > 0 and trigger_times[first] - trigger_times[first - 1] <= maximum_gap:
        first -= 1
    while last + 1 < len(trigger_times) and trigger_times[last + 1] - trigger_times[last] <= maximum_gap:
        last += 1
    return first, last


def _find_segments(raw, specifications, trigger_description, maximum_gap):
    trigger_times = _trigger_times(raw, trigger_description)
    eeg_ms = trigger_times * 1000.0
    segments = []
    for destination, json_path in specifications:
        alignment = match_event_times(eeg_ms, _json_stimulus_times(json_path))
        first, last = _include_adjacent_triggers(
            int(alignment.eeg_indices[0]),
            int(alignment.eeg_indices[-1]),
            trigger_times,
            maximum_gap,
        )
        segments.append((destination, json_path, first, last, alignment))

    ordered = sorted(segments, key=lambda item: item[2])
    for left, right in zip(ordered, ordered[1:]):
        if left[3] >= right[2]:
            raise ValueError(
                f"Найденные участки {left[0]} и {right[0]} пересекаются. "
                "Разделение остановлено."
            )
    return trigger_times, segments


def _verify_export(bdf_path, json_path, trigger_description):
    exported = mne.io.read_raw_bdf(bdf_path, preload=False)
    try:
        eeg_ms = _trigger_times(exported, trigger_description) * 1000.0
        json_ms = _json_stimulus_times(json_path)
        alignment = match_event_times(eeg_ms, json_ms)
    finally:
        exported.close()
    print(
        f"Проверка {bdf_path}: EEG {len(eeg_ms)}, JSON {len(json_ms)}, "
        f"пар {len(alignment.eeg_indices)}, медианная ошибка "
        f"{np.median(np.abs(alignment.residual_ms)):.1f} мс"
    )


def split_recording(
    bdf_path,
    specifications,
    output_root,
    padding=2.0,
    maximum_gap=5.0,
    trigger_description=DEFAULT_TRIGGER,
    overwrite=False,
):
    raw = mne.io.read_raw_bdf(bdf_path, preload=False)
    trigger_times, segments = _find_segments(
        raw, specifications, trigger_description, maximum_gap,
    )

    plans = []
    for destination, json_path, first, last, alignment in segments:
        start = max(0.0, trigger_times[first] - padding)
        end = min(raw.times[-1], trigger_times[last] + padding)
        plans.append((destination, json_path, start, end, first, last, alignment))
        print(
            f"{destination}: {start:.3f}–{end:.3f} с, "
            f"триггеры {first}–{last}, сопоставлено "
            f"{len(alignment.eeg_indices)} событий, "
            f"медианная ошибка {np.median(np.abs(alignment.residual_ms)):.1f} мс"
        )

    for destination, json_path, start, end, *_ in plans:
        folder = output_root / destination
        bdf_output = folder / "rec.bdf"
        if bdf_output.exists() and not overwrite:
            raise FileExistsError(
                f"{bdf_output} уже существует. Добавьте --overwrite для замены."
            )

    for destination, json_path, start, end, *_ in plans:
        folder = output_root / destination
        bdf_output = folder / "rec.bdf"
        folder.mkdir(parents=True, exist_ok=True)
        segment = raw.copy().crop(tmin=start, tmax=end, include_tmax=True).load_data()
        mne.export.export_raw(
            bdf_output,
            segment,
            fmt="bdf",
            physical_range="auto",
            overwrite=overwrite,
        )
        shutil.copy2(json_path, folder / "timestamps.json")
        contrasts = json_path.parent / "P300_measured_contrasts.csv"
        if contrasts.exists():
            shutil.copy2(contrasts, folder / contrasts.name)
        _verify_export(bdf_output, folder / "timestamps.json", trigger_description)
        print(f"Сохранено: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdf", required=True, type=Path, help="Общий файл rec.bdf")
    parser.add_argument(
        "--segment",
        required=True,
        action="append",
        type=_segment_spec,
        metavar="CENTER/RECORDING=JSON",
        help="Добавьте параметр отдельно для каждого обрабатываемого эксперимента.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--padding", type=float, default=2.0)
    parser.add_argument("--maximum-adjacent-gap", type=float, default=5.0)
    parser.add_argument("--trigger-description", default=DEFAULT_TRIGGER)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    split_recording(
        args.bdf,
        args.segment,
        args.output_root,
        padding=args.padding,
        maximum_gap=args.maximum_adjacent_gap,
        trigger_description=args.trigger_description,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
