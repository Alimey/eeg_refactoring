"""Автоматический поиск морганий и подсчёт затронутых эпох."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import pandas as pd

from analysis_scope import configure_experiment, result_directory, transition_mode
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from blink_detection import settings as cfg
from blink_detection.detection import detect_blinks, flag_epochs, frontal_signal
from blink_detection.plots import plot_overview


def epoch_metadata(center, recording):
    """Метки и времена эпох — те же, что в основном анализе; сами данные не храним."""
    epochs = person_process(center, recording, include_event_details=True)
    metadata = epochs.metadata.reset_index(drop=True).copy()
    del epochs
    return metadata


def summarize(center, recording, table, detection, names, duration_s):
    n = len(table)
    both = table.blink_analysis_window & table.ptp_over_threshold
    return dict(
        center=center, recording=recording, transition_mode=transition_mode(),
        frontal_channels=";".join(names), polarity=detection["polarity"],
        threshold_uv=round(detection["threshold_uv"], 1), blinks=len(detection["samples"]),
        blinks_per_min=round(len(detection["samples"]) / duration_s * 60, 2), epochs=n,
        epochs_blink=int(table.blink_epoch.sum()),
        epochs_blink_pct=round(100 * table.blink_epoch.mean(), 1),
        epochs_blink_analysis_window=int(table.blink_analysis_window.sum()),
        epochs_blink_analysis_window_pct=round(100 * table.blink_analysis_window.mean(), 1),
        epochs_ptp_over_threshold=int(table.ptp_over_threshold.sum()),
        epochs_ptp_over_threshold_pct=round(100 * table.ptp_over_threshold.mean(), 1),
        epochs_both_criteria=int(both.sum()),
    )


def analyze_recording(center, recording, output_root):
    print(f"\n=== Моргания: center {center} / {recording} ===", flush=True)
    metadata = epoch_metadata(center, recording)
    raw = mne.io.read_raw_bdf(BASE_DATA_DIR / f"center_{center}" / recording / FILE_NAMES["EEG"],
                              preload=False, verbose=False)
    sfreq = raw.info["sfreq"]
    signal, names = frontal_signal(raw)
    detection = detect_blinks(signal, sfreq)
    detection["band"] = "–".join(f"{value:g}" for value in cfg.BLINK_BAND_HZ)
    blink_ms = (detection["samples"] + raw.first_samp) / sfreq * 1000
    flags = flag_epochs(metadata.eeg_time_ms, blink_ms, detection["filtered"], sfreq, raw.first_samp)
    table = pd.concat([metadata, flags], axis=1)
    folder = result_directory(output_root, int(center)) / recording
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "epochs.csv", index=False)
    pd.DataFrame(dict(time_s=blink_ms / 1000, amplitude_uv=detection["amplitudes_uv"],
                      width_ms=detection["widths_ms"])).to_csv(folder / "blinks.csv", index=False)
    by_condition = table.pivot_table(index="direction", columns="dE", values="blink_analysis_window",
                                     aggfunc=["sum", "count"])
    by_condition.to_csv(folder / "blink_epochs_by_condition.csv")
    fig = plot_overview(recording, detection, sfreq, table)
    fig.savefig(folder / "blink_overview.png", dpi=cfg.DPI)
    plt.close(fig)
    summary = summarize(center, recording, table, detection, names, raw.n_times / sfreq)
    raw.close()
    print(f"  каналы {summary['frontal_channels']}, порог {summary['threshold_uv']} мкВ; "
          f"морганий {summary['blinks']} ({summary['blinks_per_min']}/мин); "
          f"эпох с морганием: {summary['epochs_blink']}/{summary['epochs']} "
          f"({summary['epochs_blink_pct']}%), в окне −200…300 мс: "
          f"{summary['epochs_blink_analysis_window']} ({summary['epochs_blink_analysis_window_pct']}%); "
          f"размах > {cfg.PTP_THRESHOLD_UV:g} мкВ: {summary['epochs_ptp_over_threshold']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.RESULTS_DIR))
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    summaries, errors = [], []
    for center, index in subjects:
        recording = DATA_FOLDERS_DICT[center][index]
        try:
            summaries.append(analyze_recording(center, recording, args.output_dir))
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            errors.append(f"{recording}: {error}")
            print(f"ОШИБКА: {errors[-1]}", flush=True)
    for center in sorted({row["center"] for row in summaries}):
        folder = result_directory(args.output_dir, int(center))
        pd.DataFrame([row for row in summaries if row["center"] == center]).to_csv(
            folder / "summary.csv", index=False)
        print(f"Сводка: {folder / 'summary.csv'}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
