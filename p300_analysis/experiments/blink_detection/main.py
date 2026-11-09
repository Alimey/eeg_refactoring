"""
Моргания по очереди для каждого испытуемого из SUBJECTS (settings.py / settings_local.py):
поиск и подсчёт, таблицы морганий и задетых эпох, картинки кусочков ленты вокруг
морганий, затем вся лента записи в окне (закройте его, чтобы перейти дальше).
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import mne
import pandas as pd

from analysis_scope import configure_experiment, result_directory, transition_mode
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from blink_detection import settings as cfg
from blink_detection.detection import blinks_table, detect_blinks, flag_epochs, frontal_signal
from blink_detection.plots import plot_overview
from blink_detection.tape import ensure_interactive_backend, open_tape, save_snippets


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
        blinks_positive=int((detection["polarities"] > 0).sum()),
        blinks_negative=int((detection["polarities"] < 0).sum()),
        threshold_positive_uv=detection["thresholds_uv"].get(1.0, float("nan")),
        threshold_negative_uv=detection["thresholds_uv"].get(-1.0, float("nan")),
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


def analyze_recording(center, recording, output_root, snippets=cfg.SAVE_BLINK_SNIPPETS, tape=False):
    print(f"\n=== Моргания: center {center} / {recording} ===", flush=True)
    metadata = epoch_metadata(center, recording)
    raw = mne.io.read_raw_bdf(BASE_DATA_DIR / f"center_{center}" / recording / FILE_NAMES["EEG"],
                              preload=False, verbose=False)
    try:
        sfreq = raw.info["sfreq"]
        first_s = raw.first_samp / sfreq
        signal, names, excluded = frontal_signal(raw)
        detection = detect_blinks(signal, sfreq)
        detection["band"] = "–".join(f"{value:g}" for value in cfg.BLINK_BAND_HZ)
        blink_ms = (detection["samples"] + raw.first_samp) / sfreq * 1000
        flags = flag_epochs(metadata.eeg_time_ms, blink_ms, detection["filtered"], sfreq, raw.first_samp)
        table = pd.concat([metadata, flags], axis=1)
        # Номер эпохи с 1 — порядок эпох основного анализа в выбранном режиме переходов.
        table.insert(0, "epoch_number", range(1, len(table) + 1))
        table.insert(1, "time_s", (table.eeg_time_ms / 1000 - first_s).round(3))
        blinks = blinks_table(blink_ms, detection, table, first_s)

        folder = result_directory(output_root, int(center)) / recording
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / "epochs.csv", index=False)
        blinks.to_csv(folder / "blinks.csv", index=False)
        columns = [c for c in ("epoch_number", "time_s", "json_index", "transition", "direction", "dE",
                               "blink_ids_analysis", "blink_ids_epoch", "frontal_ptp_uv") if c in table]
        table.loc[table.blink_epoch, columns].to_csv(folder / "blink_epochs.csv", index=False)
        by_condition = table.pivot_table(index="direction", columns="dE", values="blink_analysis_window",
                                         aggfunc=["sum", "count"])
        by_condition.to_csv(folder / "blink_epochs_by_condition.csv")
        fig = plot_overview(recording, detection, sfreq, table)
        fig.savefig(folder / "blink_overview.png", dpi=cfg.DPI)
        plt.close(fig)
        summary = summarize(center, recording, table, detection, names, raw.n_times / sfreq)
        summary["excluded_frontal_channels"] = "; ".join(f"{k}: {v}" for k, v in excluded.items())
        sign_text = "обе полярности" if summary["polarity"] == "both" else f"знак {summary['polarity']:+.0f}"
        threshold_text = "; ".join(f"{sign:+.0f}: {value:.1f} мкВ" for sign, value in detection["thresholds_uv"].items())
        print(f"  каналы {summary['frontal_channels']}, {sign_text}, порог {threshold_text}; "
              f"морганий {summary['blinks']} ({summary['blinks_per_min']}/мин); "
              f"положительных {summary['blinks_positive']}, отрицательных {summary['blinks_negative']}; "
              f"эпох с морганием: {summary['epochs_blink']}/{summary['epochs']} "
              f"({summary['epochs_blink_pct']}%), в окне −200…300 мс: "
              f"{summary['epochs_blink_analysis_window']} ({summary['epochs_blink_analysis_window_pct']}%); "
              f"размах > {cfg.PTP_THRESHOLD_UV:g} мкВ: {summary['epochs_ptp_over_threshold']}", flush=True)
        print(f"  Таблицы: {folder / 'blinks.csv'} (время, амплитуда, номера эпох), "
              f"{folder / 'blink_epochs.csv'}", flush=True)
        if snippets:
            count = save_snippets(raw, blinks, table, folder / "blink_snippets", recording,
                                  detection["polarity"])
            print(f"  Картинки морганий: {count} в {folder / 'blink_snippets'}", flush=True)
        if tape:
            open_tape(raw, blinks, table, f"center {center} / {recording}: морганий {len(blinks)}")
    finally:
        raw.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.RESULTS_DIR))
    parser.add_argument("--no-tape", action="store_true", help="Не открывать ленты (только расчёт и картинки)")
    parser.add_argument("--no-snippets", action="store_true", help="Не сохранять картинки морганий")
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    tape = cfg.OPEN_TAPE and not args.no_tape
    if tape and not ensure_interactive_backend():
        print("Не удалось открыть окно matplotlib: ленты не будут показаны. Запустите скрипт из "
              "обычного терминала (не во вкладке графиков PyCharm/Spyder/Jupyter).", flush=True)
        tape = False
    if not tape:
        plt.switch_backend("Agg")
    summaries, errors = [], []
    for center, index in subjects:
        recording = DATA_FOLDERS_DICT[center][index]
        try:
            summaries.append(analyze_recording(center, recording, args.output_dir,
                                                snippets=cfg.SAVE_BLINK_SNIPPETS and not args.no_snippets,
                                                tape=tape))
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
