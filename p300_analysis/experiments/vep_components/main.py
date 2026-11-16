"""Поиск кандидатов в общие компоненты VEP без xDAWN и разбиения эпох."""

import argparse
import json
from pathlib import Path, PurePath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DATA_FOLDERS_DICT, DIRECTIONS
from analysis_scope import configure_experiment, result_directory, selected_transitions, transition_mode
from data_loading import person_process
from vep_components import settings as cfg
from vep_components.analysis import balanced_views, cell_averages, compare_components
from vep_components.plotting import plot_topographies, plot_waveforms


def json_path(value):
    """Пути настроек сохраняются строками; прочие неподдерживаемые типы — ошибка."""
    if isinstance(value, PurePath):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_subject(center, recording):
    epochs = person_process(center, recording, include_event_details=True)
    picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    picks = [i for i in picks if np.isfinite(epochs.info["chs"][i]["loc"][:3]).all()
             and np.linalg.norm(epochs.info["chs"][i]["loc"][:3]) > 0]
    if len(picks) < 4:
        raise ValueError(f"{recording}: недостаточно EEG-каналов с координатами")
    epochs.pick(picks)
    labels = [(row.transition, row.direction, row.dE)
              if row.direction in DIRECTIONS and row.dE in CONTRASTS else None
              for row in epochs.metadata.itertuples()]
    cells, counts = cell_averages(epochs.get_data() * 1e6, labels)
    return dict(name=recording, cells=cells, counts=counts, info=epochs.info.copy(),
                times=epochs.times * 1000, n_epochs=len(epochs),
                n_unlabeled=sum(label is None for label in labels))


def prepare_channels(subjects):
    common = [name for name in subjects[0]["info"]["ch_names"]
              if all(name in subject["info"]["ch_names"] for subject in subjects)]
    names_lower = {name.lower(): name for name in common}
    missing = [name for name in cfg.ROI_CHANNELS if name.lower() not in names_lower]
    if missing:
        raise ValueError(f"Нет общих хороших каналов ROI: {missing}. Задайте ROI_CHANNELS в settings.py.")
    if len(common) < 4:
        raise ValueError("Нужно минимум четыре общих EEG-канала для сравнения топографий")
    times = subjects[0]["times"]
    for subject in subjects:
        if subject["times"].shape != times.shape or not np.allclose(subject["times"], times):
            raise ValueError("Временные сетки записей различаются; требуется единая частота дискретизации")
        indices = [subject["info"]["ch_names"].index(name) for name in common]
        subject["info"] = mne.pick_info(subject["info"], indices)
        for key, value in subject["cells"].items():
            value = value[indices]
            subject["cells"][key] = value - value.mean(axis=0, keepdims=True)
    roi = [common.index(names_lower[name.lower()]) for name in cfg.ROI_CHANNELS]
    return subjects[0]["info"], times, roi


def analyze_center(center, recordings, output_root):
    subjects = []
    for recording in recordings:
        print(f"\n=== Компоненты VEP: центр {center}, {recording} ===", flush=True)
        subjects.append(load_subject(center, recording))
    info, times, roi = prepare_channels(subjects)
    names = [subject["name"] for subject in subjects]
    folder = result_directory(output_root, int(center))
    folder.mkdir(parents=True, exist_ok=True)
    counts = [dict(subject=s["name"], transition=key[0], direction=key[1], nominal_dE=key[2],
                   n_epochs=s["counts"].get(key, 0))
              for s in subjects for key in [(t, d, c) for t in selected_transitions()
                                            for d in DIRECTIONS for c in CONTRASTS]]
    pd.DataFrame(counts).to_csv(folder / "epoch_counts.csv", index=False)
    manifest = dict(center=center, subjects=names, channels=info["ch_names"],
                    transition_mode=transition_mode(),
                    roi_channels=[info["ch_names"][i] for i in roi], reference="common EEG average",
                    settings={k: v for k, v in vars(cfg).items() if k.isupper()},
                    excluded_transition_labels={s["name"]: s["n_unlabeled"] for s in subjects},
                    retained_epochs={s["name"]: s["n_epochs"] for s in subjects})
    (folder / "settings.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=json_path), encoding="utf-8")
    for transition in selected_transitions():
        destination = folder / transition
        destination.mkdir(exist_ok=True)
        views, selection = balanced_views(subjects, transition, DIRECTIONS, CONTRASTS)
        pd.DataFrame(selection).to_csv(destination / "conditions.csv", index=False)
        excluded = [row for row in selection if row["view"] == "all" and not row["included"]]
        if excluded:
            print(f"  {transition}: исключено общих условий {len(excluded)}; см. conditions.csv", flush=True)
        if not views:
            raise ValueError(f"{transition}: нет общих цветовых условий у выбранных записей")
        for pattern in ("topography_*.png", "subject_*.png"):
            for old_plot in destination.glob(pattern):
                old_plot.unlink()
        analyses, peak_tables, summary_tables = {}, [], []
        for view, waves in views.items():
            analyses[view] = compare_components(waves, times, roi, names)
            _, peaks, summary, maps = analyses[view]
            peak_tables.append(peaks.assign(view=view))
            summary_tables.append(summary.assign(view=view))
            print(f"  {transition}, {view}: кандидатов {len(summary)}", flush=True)
            plot_topographies(maps, peaks, info, names, center, transition, view, destination)
        pd.concat(peak_tables, ignore_index=True).to_csv(destination / "individual_peaks.csv", index=False)
        pd.concat(summary_tables, ignore_index=True).to_csv(destination / "component_summary.csv", index=False)
        np.savez_compressed(destination / "waveforms.npz", times_ms=times,
                            channels=np.array(info["ch_names"]), subjects=np.array(names), **views)
        plot_waveforms(views, analyses, times, roi, names, center, transition, destination)
    print(f"Результаты: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--output-dir", type=Path, default=Path(cfg.RESULTS_DIR))
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    centers = [args.center] if args.center is not None else sorted({center for center, _ in subjects})
    for center in centers:
        recordings = (DATA_FOLDERS_DICT[center] if args.center is not None else
                      [DATA_FOLDERS_DICT[c][i] for c, i in subjects if c == center])
        analyze_center(center, recordings, args.output_dir)


if __name__ == "__main__":
    main()
