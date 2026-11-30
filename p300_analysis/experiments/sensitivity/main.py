"""Чувствительность: сравнение SNR между контрастами по участникам одного или всех центров."""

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

import pandas as pd

from analysis_scope import TRANSITION_TITLES, transition_mode
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from data_loading import person_process
from group_analysis import project_subject_epochs
from sensitivity.analysis import (
    DEFAULT_COMPONENT_WINDOWS, DEFAULT_SEED, epoch_conditions,
)
from sensitivity.group import (
    adjacent_comparisons, combine_participants, group_curve, participant_snr, recording_erps,
)
from sensitivity.group_plotting import plot_group_curve, plot_group_heatmap, plt


def analyze_recording(center, recording):
    input_folder = BASE_DATA_DIR / f"center_{center}" / recording
    with (input_folder / FILE_NAMES["timestamps"]).open(encoding="utf-8") as stream:
        records = json.load(stream)
    epochs = person_process(center, recording)
    projected_uv, diagnostics = project_subject_epochs(center, recording, epochs)
    signals = projected_uv * (diagnostics["sign"] * 1e-6)
    conditions = epoch_conditions(epochs.metadata, records)
    return epochs.times, recording_erps(signals, conditions)


def save_group(cfg, participants, folder, windows, scope, center=None):
    mode = transition_mode()
    title = f"{TRANSITION_TITLES[mode]} · xDAWN · все эпохи условия"
    seed = getattr(cfg, "SEED", DEFAULT_SEED)
    folder.mkdir(parents=True, exist_ok=True)
    participants.to_csv(folder / "participant_snr.csv", index=False)

    curves, comparisons = [], []
    for component, window in windows.items():
        sample = participants[participants.component == component]
        tag = component.lower()
        window_label = f"{1000 * window[0]:g}–{1000 * window[1]:g} мс"
        component_title = f"{title} · {component} {window_label}"
        if center is not None:
            curve = group_curve(sample)
            curves.append(curve.assign(component=component))
            fig = plot_group_curve(curve, center, component_title)
            try:
                fig.savefig(folder / f"group_snr_by_contrast_{tag}.png", dpi=180)
            finally:
                plt.close(fig)
        for method, column, label in (
            ("power", "snr_linear", "отношение мощностей"),
            ("amplitude", "snr_amplitude", "амплитуда пика / RMS фона"),
        ):
            pairs = adjacent_comparisons(sample, column, seed)
            comparisons.append(pairs.assign(component=component, metric=method))
            fig = plot_group_heatmap(pairs, scope, component_title, label)
            try:
                fig.savefig(folder / f"group_adjacent_heatmap_{tag}_{method}.png", dpi=180)
            finally:
                plt.close(fig)

    if curves:
        pd.concat(curves, ignore_index=True).to_csv(folder / "group_snr_by_contrast.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(folder / "group_adjacent_comparisons.csv", index=False)
    n_participants = participants.loc[participants.snr_linear.notna(), "participant"].nunique()
    print(f"Групповые результаты для {n_participants} участников сохранены в {folder}")


def analyze_center(center, recordings):
    summaries = {}
    for recording in recordings:
        print(f"\nЧувствительность · центр {center} · {recording}", flush=True)
        try:
            summaries[recording] = analyze_recording(center, recording)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Ошибка в записи {recording}: {error}", file=sys.stderr, flush=True)
    print(f"Центр {center}. Обработано записей: {len(summaries)} из {len(recordings)}", flush=True)
    return summaries


def analyze_centers(cfg, centers, output_root):
    mode = transition_mode()
    windows = {
        component: getattr(cfg, f"{component}_WINDOW_S", default)
        for component, default in DEFAULT_COMPONENT_WINDOWS.items()
    }
    participant_ids = getattr(cfg, "PARTICIPANT_IDS", {})
    center_tables = {}
    incomplete = False
    for center in centers:
        recordings = DATA_FOLDERS_DICT[center]
        summaries = analyze_center(center, recordings)
        incomplete |= len(summaries) != len(recordings)
        if not summaries:
            continue
        ids = {name: participant_ids.get((center, name), participant_ids.get(name, name))
               for name in summaries}
        participants = participant_snr(summaries, ids, windows)
        folder = output_root / f"center_{center}" / mode / "group"
        save_group(cfg, participants, folder, windows, f"центр {center}", center=center)
        if not participants.empty:
            center_tables[center] = participants

    if getattr(cfg, "ALL_CENTERS", False):
        if len(center_tables) < 2:
            print("Для общей хитмапы нужны данные хотя бы двух центров.", file=sys.stderr, flush=True)
            return 1
        combined = combine_participants(center_tables, participant_ids)
        scope = "центры " + ", ".join(map(str, center_tables))
        folder = output_root / "combined_centers" / mode / "group"
        save_group(cfg, combined, folder, windows, scope)
    return int(incomplete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if not (HERE / "settings.py").is_file():
        parser.error("Скопируйте settings.example.py в settings.py и выберите центр.")
    from sensitivity import settings

    if getattr(settings, "ALL_CENTERS", False):
        centers = sorted(center for center, recordings in DATA_FOLDERS_DICT.items() if recordings)
        if not centers:
            parser.error("В DATA_FOLDERS_DICT нет записей.")
    else:
        if not DATA_FOLDERS_DICT.get(settings.CENTER):
            parser.error(f"В DATA_FOLDERS_DICT нет записей для центра {settings.CENTER}.")
        centers = [settings.CENTER]
    return analyze_centers(settings, centers, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
