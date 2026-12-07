"""Диагностика сопоставления событий timestamps.json и BDF."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import mne
import numpy as np
import pandas as pd

from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from analysis_scope import configure_experiment
from event_alignment import match_event_times
from sync_quality_analysis.metrics import synchronization_metrics
from sync_quality_analysis import settings as cfg
from sync_quality_analysis.settings import RESULTS_DIR, STIM_TYPES, TRIGGER_DESCRIPTION
from sync_quality_analysis.plotting import plot_clock_regression, plot_sync_quality




def _recording_spec(value):
    try:
        center, recording = value.split(":", 1)
        return int(center), recording
    except ValueError as error:
        raise argparse.ArgumentTypeError("Ожидается CENTER:RECORDING") from error


def analyze_recording(center, recording, output_root=RESULTS_DIR):
    input_folder = BASE_DATA_DIR / f"center_{center}" / recording
    bdf_path = input_folder / FILE_NAMES["EEG"]
    json_path = input_folder / FILE_NAMES["timestamps"]
    print(f"\n=== Синхронизация: center {center} / {recording} ===", flush=True)

    raw = mne.io.read_raw_bdf(bdf_path, preload=False)
    try:
        events, _ = mne.events_from_annotations(
            raw, event_id={TRIGGER_DESCRIPTION: 1}, verbose=False,
        )
        eeg_ms = (events[:, 0] - raw.first_samp) / raw.info["sfreq"] * 1000.0
    finally:
        raw.close()
    with json_path.open(encoding="utf-8") as file:
        records = json.load(file)
    json_ms = np.asarray([
        record["timestamp"] for record in records
        if record.get("type") in STIM_TYPES
    ], dtype=float)

    alignment = match_event_times(eeg_ms, json_ms)
    summary, pairs, unmatched = synchronization_metrics(
        center, recording, eeg_ms, json_ms, alignment,
    )
    folder = Path(output_root) / f"{center}_center" / recording
    folder.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(folder / "matched_events.csv", index=False)
    unmatched.to_csv(folder / "unmatched_events.csv", index=False)
    plot_sync_quality(summary, pairs["residual_ms"], folder / "sync_quality.png")
    plot_clock_regression(summary, pairs, folder / "clock_regression.png")
    print(
        f"  JSON {summary['json_matched']} / {summary['json_events']}; "
        f"EEG {summary['eeg_matched']} / {summary['eeg_events']}; "
        f"медиана |ошибки| {summary['residual_median_abs_ms']:.1f} мс; "
        f"P95 {summary['residual_p95_abs_ms']:.1f} мс; "
        f"a={summary['clock_rate_a']:.9f}",
        flush=True,
    )
    return summary


def run(recordings, output_root=RESULTS_DIR):
    summaries, errors = [], []
    for center, recording in recordings:
        try:
            summaries.append(analyze_recording(center, recording, output_root))
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as error:
            message = f"center {center} / {recording}: {error}"
            errors.append(message)
            print(f"ОШИБКА: {message}", flush=True)
    for center in sorted({center for center, _ in recordings}):
        rows = [row for row in summaries if row["center"] == center]
        if rows:
            folder = Path(output_root) / f"{center}_center"
            pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False)
            print(f"Итоговая таблица: {folder / 'summary.csv'}", flush=True)
    return summaries, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument(
        "--recording", action="append", type=_recording_spec,
        metavar="CENTER:RECORDING",
        help="Обработать указанную запись; параметр можно повторять.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(RESULTS_DIR))
    args = parser.parse_args()
    if args.recording:
        recordings = args.recording
    elif args.center is not None:
        recordings = [
            (args.center, recording) for recording in DATA_FOLDERS_DICT[args.center]
        ]
    else:
        recordings = [
            (center, DATA_FOLDERS_DICT[center][index])
            for center, index in configure_experiment(cfg.SUBJECTS)
        ]
    _, errors = run(recordings, args.output_dir)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
