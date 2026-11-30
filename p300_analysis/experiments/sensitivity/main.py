"""Чувствительность: сравнение SNR между контрастами по участникам одного или всех центров."""

import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parents[1]),
    str(HERE.parent),
    str(HERE.parent / "de_recalculation"),
]

import pandas as pd

from analysis_scope import TRANSITION_TITLES, transition_mode
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, DIRECTIONS, FILE_NAMES
from data_loading import person_process
from group_analysis import project_subject_epochs
from sensitivity.analysis import (
    DEFAULT_COMPONENT_WINDOWS, DEFAULT_SEED, epoch_conditions,
)
from sensitivity.group import (
    adjacent_comparisons, group_curve, participant_snr, recording_erps,
)
from sensitivity.group_plotting import plot_group_curve, plot_group_heatmap, plot_n145_curves, plt


def analyze_recording(center, recording):
    input_folder = BASE_DATA_DIR / f"center_{center}" / recording
    with (input_folder / FILE_NAMES["timestamps"]).open(encoding="utf-8") as stream:
        records = json.load(stream)
    epochs = person_process(center, recording)
    projected_uv, diagnostics = project_subject_epochs(center, recording, epochs)
    signals = projected_uv * (diagnostics["sign"] * 1e-6)
    conditions = epoch_conditions(epochs.metadata, records)
    return epochs.times, recording_erps(signals, conditions)


def save_group(cfg, participants, folder, windows, scope):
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
        curve = group_curve(sample)
        curves.append(curve.assign(component=component))
        fig = plot_group_curve(curve, scope, component_title)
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

    pd.concat(curves, ignore_index=True).to_csv(folder / "group_snr_by_contrast.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(folder / "group_adjacent_comparisons.csv", index=False)
    n_participants = participants.loc[participants.snr_linear.notna(), "participant"].nunique()
    print(f"Групповые результаты для {n_participants} участников сохранены в {folder}")


def save_individual_snr(participants, folder, transition):
    n145 = participants[participants.component == "N145"]
    if n145.empty:
        return

    for index, (participant, sample) in enumerate(n145.groupby("participant"), start=1):
        label = re.sub(r"[^\w.-]+", "_", str(participant)).strip("._") or "participant"
        destination = folder / f"{index:02d}_{label}"
        destination.mkdir(parents=True, exist_ok=True)
        by_direction = sample.pivot(index="nominal_dE", columns="direction", values="snr_amplitude")
        by_direction = by_direction.reindex(columns=DIRECTIONS)
        fig = plot_n145_curves(by_direction.items(), f"Участник {participant} · N145 по направлениям", transition)
        try:
            fig.savefig(destination / "snr_n145_amplitude.png", dpi=180)
        finally:
            plt.close(fig)

    components = ["peak_amplitude_uv", "noise_rms_uv"]
    values = n145[["participant", "nominal_dE", "snr_amplitude", *components]].copy()
    values.loc[values.snr_amplitude.isna(), components] = float("nan")
    averages = values.groupby(["participant", "nominal_dE"], as_index=False).mean()
    for metric, filename, label in (
        ("snr_amplitude", "all_participants.png", "Амплитудный SNR N145"),
        ("peak_amplitude_uv", "all_participants_amplitude.png", "Амплитуда N145, мкВ"),
        ("noise_rms_uv", "all_participants_noise.png", "RMS фона, мкВ"),
    ):
        curves = [(person, sample.set_index("nominal_dE")[metric])
                  for person, sample in averages.groupby("participant")]
        fig = plot_n145_curves(curves, f"Участники · {label}, среднее по направлениям", transition,
                               ylabel=label, show_control=(metric == "snr_amplitude"))
        try:
            fig.savefig(folder / filename, dpi=180)
        finally:
            plt.close(fig)
    print(f"Индивидуальные графики сохранены в {folder}")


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
    all_centers = getattr(cfg, "ALL_CENTERS", False)
    aliases = getattr(cfg, "PARTICIPANT_IDS", {})
    waveforms, ids = {}, {}
    processed_centers = []
    incomplete = False
    for center in centers:
        recordings = DATA_FOLDERS_DICT[center]
        summaries = analyze_center(center, recordings)
        incomplete |= len(summaries) != len(recordings)
        if not summaries:
            continue
        processed_centers.append(center)
        explicit_ids = {aliases[(center, name)] for name in recordings if (center, name) in aliases}
        for name, summary in summaries.items():
            label = aliases.get((center, name), aliases.get(name, name))
            key = f"center_{center}/{name}" if all_centers else name
            if all_centers:
                label = f"shared/{label}" if label in explicit_ids else f"center_{center}/{label}"
            waveforms[key] = summary
            ids[key] = label

    if waveforms:
        if all_centers:
            scope_dir = "combined_centers"
            scope = "центры " + ", ".join(map(str, processed_centers))
        else:
            center = processed_centers[0]
            scope_dir = f"center_{center}"
            scope = f"центр {center}"
        participants = participant_snr(waveforms, ids, windows, getattr(cfg, "SEED", DEFAULT_SEED))
        save_group(cfg, participants, output_root / scope_dir / mode / "group", windows, scope)
        individual_folder = output_root / "indivisual_SNR" / scope_dir / mode / "n145_amplitude"
        save_individual_snr(participants, individual_folder, TRANSITION_TITLES[mode])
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
