"""Чувствительность: сравнение SNR между контрастами по участникам центра."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parents[1]),
    str(HERE.parent),
    str(HERE.parent / "de_recalculation"),
]

import mne

from analysis_scope import TRANSITION_TITLES, transition_mode
from blink_detection.channels import find_channels
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from sensitivity.analysis import (
    DEFAULT_N145_WINDOW_S, DEFAULT_SEED, epoch_conditions,
)
from sensitivity.group import adjacent_comparisons, group_curve, participant_snr, recording_erps
from sensitivity.group_plotting import plot_group_curve, plot_group_heatmap, plt


def analyze_recording(cfg, recording):
    mode = transition_mode(cfg.EPOCH_TRANSITION)
    input_folder = BASE_DATA_DIR / f"center_{cfg.CENTER}" / recording
    with (input_folder / FILE_NAMES["timestamps"]).open(encoding="utf-8") as stream:
        records = json.load(stream)
    epochs = person_process(cfg.CENTER, recording, transition=mode)

    eeg_names = [epochs.ch_names[i] for i in mne.pick_types(epochs.info, eeg=True, exclude="bads")]
    channels = find_channels(eeg_names, cfg.ROI_CHANNELS)
    if not channels or len(set(channels)) != len(cfg.ROI_CHANNELS):
        raise ValueError(f"Нужны доступные EEG-каналы ROI_CHANNELS из settings.py. Найдены {channels}, "
                         f"заданы {list(cfg.ROI_CHANNELS)}.")

    conditions = epoch_conditions(epochs.metadata, records)
    signals = epochs.get_data(picks=channels).mean(axis=1)
    return epochs.times, recording_erps(signals, conditions)


def save_group(cfg, recording_waveforms, output_root):
    mode = transition_mode(cfg.EPOCH_TRANSITION)
    title = f"{TRANSITION_TITLES[mode]} · все эпохи условия"
    participants = participant_snr(
        recording_waveforms, getattr(cfg, "PARTICIPANT_IDS", {}), cfg.SIGNAL_WINDOW_S,
        getattr(cfg, "N145_WINDOW_S", DEFAULT_N145_WINDOW_S),
    )
    curve = group_curve(participants)
    seed = getattr(cfg, "SEED", DEFAULT_SEED)
    power = adjacent_comparisons(participants, "snr_linear", seed)
    amplitude = adjacent_comparisons(participants, "snr_amplitude", seed)

    folder = output_root / f"center_{cfg.CENTER}" / mode / "group"
    folder.mkdir(parents=True, exist_ok=True)
    participants.to_csv(folder / "participant_snr.csv", index=False)
    curve.to_csv(folder / "group_snr_by_contrast.csv", index=False)
    power.to_csv(folder / "group_adjacent_comparisons.csv", index=False)
    amplitude.to_csv(folder / "group_adjacent_comparisons_amplitude.csv", index=False)
    for filename, fig in (
        ("group_snr_by_contrast.png", plot_group_curve(curve, cfg.CENTER, title)),
        ("group_adjacent_heatmap.png", plot_group_heatmap(power, cfg.CENTER, title, "отношение мощностей")),
        ("group_adjacent_heatmap_amplitude.png",
         plot_group_heatmap(amplitude, cfg.CENTER, title, "амплитуда N145 / RMS фона")),
    ):
        try:
            fig.savefig(folder / filename, dpi=180)
        finally:
            plt.close(fig)
    n_participants = participants.loc[participants.snr_linear.notna(), "participant"].nunique()
    print(f"Групповые результаты для {n_participants} участников сохранены в {folder}")


def analyze_center(cfg, recordings, output_root):
    summaries = {}
    for recording in recordings:
        print(f"\nЧувствительность · центр {cfg.CENTER} · {recording}", flush=True)
        try:
            summaries[recording] = analyze_recording(cfg, recording)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Ошибка в записи {recording}: {error}", file=sys.stderr, flush=True)
    print(f"Центр {cfg.CENTER}. Обработано записей: {len(summaries)} из {len(recordings)}", flush=True)
    if summaries:
        save_group(cfg, summaries, output_root)
    return int(len(summaries) != len(recordings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if not (HERE / "settings.py").is_file():
        parser.error("Скопируйте settings.example.py в settings.py и выберите центр.")
    from sensitivity import settings

    recordings = DATA_FOLDERS_DICT.get(settings.CENTER)
    if not recordings:
        parser.error(f"В DATA_FOLDERS_DICT нет записей для центра {settings.CENTER}.")
    return analyze_center(settings, recordings, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
