"""Чувствительность: сравнение SNR между контрастами одного участника."""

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
    DEFAULT_BLOCK_EPOCHS, DEFAULT_SEED, compare_conditions, epoch_blocks, snr_samples,
)
from sensitivity.plotting import plot_heatmap, plt


def analyze_recording(cfg, recording, output_root):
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

    blocks = epoch_blocks(epochs.metadata, records)
    n_epochs = getattr(cfg, "N_EPOCHS_PER_BLOCK", DEFAULT_BLOCK_EPOCHS)
    seed = getattr(cfg, "SEED", DEFAULT_SEED)
    signals = epochs.get_data(picks=channels).mean(axis=1)
    samples = snr_samples(signals, epochs.times, blocks, cfg.SIGNAL_WINDOW_S, n_epochs, seed)
    conditions, comparisons = compare_conditions(samples, cfg.ALPHA, seed)

    folder = output_root / f"center_{cfg.CENTER}" / recording / mode / "by_block"
    folder.mkdir(parents=True, exist_ok=True)
    samples.to_csv(folder / "snr_by_block.csv", index=False)
    conditions.to_csv(folder / "condition_summary.csv", index=False)
    comparisons.to_csv(folder / "pairwise_comparisons.csv", index=False)
    fig = plot_heatmap(conditions, comparisons, cfg.CENTER, recording,
                       TRANSITION_TITLES[mode], cfg.ALPHA, n_epochs)
    try:
        fig.savefig(folder / "sensitivity_heatmap.png", dpi=180)
    finally:
        plt.close(fig)
    print(f"Блоков с SNR: {samples.snr_linear.count()} из {len(samples)} "
          f"({n_epochs} эпох на блок)")
    print(f"Вычислено сравнений: {comparisons.p_raw.count()} из {len(comparisons)}")
    print(f"Результаты сохранены в {folder}")


def analyze_center(cfg, recordings, output_root):
    completed = 0
    for recording in recordings:
        print(f"\nЧувствительность · центр {cfg.CENTER} · {recording}", flush=True)
        try:
            analyze_recording(cfg, recording, output_root)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Ошибка в записи {recording}: {error}", file=sys.stderr, flush=True)
        else:
            completed += 1
    print(f"Центр {cfg.CENTER}. Обработано записей: {completed} из {len(recordings)}", flush=True)
    return int(completed != len(recordings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if not (HERE / "settings.py").is_file():
        parser.error("Скопируйте settings.example.py в settings.py и выберите центр или запись.")
    from sensitivity import settings

    if settings.RECORDING is not None:
        analyze_recording(settings, settings.RECORDING, args.output_dir)
        return 0

    recordings = DATA_FOLDERS_DICT.get(settings.CENTER)
    if not recordings:
        parser.error(f"В DATA_FOLDERS_DICT нет записей для центра {settings.CENTER}.")
    return analyze_center(settings, recordings, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
