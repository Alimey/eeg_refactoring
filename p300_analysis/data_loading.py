"""Загрузка ЭЭГ, синхронизация событий и создание эпох."""

import json
import mne
import numpy as np
import pandas as pd

from config import BASE_DATA_DIR, FILE_NAMES
from event_alignment import match_event_times
from event_filtering import filter_bad_json_events
from analysis_scope import selected_transitions, transition_mode


def person_process(center, folder_name, include_event_details=False, transition=None,
                   raw_preprocess=None):
    """Создаёт эпохи; опционально добавляет индексы JSON и ошибки синхронизации."""
    mode = transition_mode(transition)
    input_folder = BASE_DATA_DIR / f"center_{center}" / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")
    if raw_preprocess is not None:
        raw_preprocess(raw)
    skip = ("edge", "bad_acq_skip", "BAD_alpha_artifact")
    raw.filter(0.5, 70.0, skip_by_annotation=skip)
    raw.notch_filter([50, 100, 150], skip_by_annotation=skip)

    with open(timestamps_path, "r", encoding="utf-8") as f:
        timestamps_json = json.load(f)
    filtered_timestamps_json, keep_mask = filter_bad_json_events(timestamps_json)

    all_events, _ = mne.events_from_annotations(raw)
    events_base = all_events[all_events[:, 2] == 1]
    json_stimulus_indices = np.array([
        i for i, event in enumerate(timestamps_json)
        if event.get("type") in ("Reference", "Test")
    ], dtype=int)
    all_stim_timestamps = np.array([
        timestamps_json[i]["timestamp"] for i in json_stimulus_indices
    ])
    alignment = match_event_times(
        events_base[:, 0] / raw.info["sfreq"] * 1000.0, all_stim_timestamps,
    )
    print(
        f"[align] EEG: {len(events_base)}, JSON: {len(all_stim_timestamps)}, "
        f"пар: {len(alignment.eeg_indices)}; без пары EEG: "
        f"{len(events_base) - len(alignment.eeg_indices)}, JSON: "
        f"{len(all_stim_timestamps) - len(alignment.json_indices)}; "
        f"ошибка |EEG–JSON|: медиана {np.median(abs(alignment.residual_ms)):.1f}, "
        f"максимум {np.max(abs(alignment.residual_ms)):.1f} мс"
    )

    # Правила очистки JSON применяются к найденным парам, а не к позиции EEG.
    labeled_records = dict(zip(np.flatnonzero(keep_mask), filtered_timestamps_json))
    allowed_transitions = selected_transitions(mode)
    mode_mask = np.array([labeled_records.get(i, {}).get("transition") in allowed_transitions
                          for i in range(len(keep_mask))], dtype=bool)
    keep = keep_mask[alignment.json_indices] & mode_mask[alignment.json_indices]
    stimulus_indices = alignment.json_indices[keep]
    events = events_base[alignment.eeg_indices[keep]]
    timestamps = pd.DataFrame([labeled_records[i] for i in stimulus_indices])
    if timestamps.empty:
        raise ValueError(f"После сопоставления и очистки JSON нет событий для режима {mode}.")
    print(f"[epochs] {mode}: {len(events)} событий; {timestamps['transition'].value_counts().to_dict()}")

    df_meta = pd.DataFrame({
        "direction": timestamps["direction"].values,
        "dE": timestamps["dE"].values,
        "eeg_time_ms": events[:, 0] / raw.info["sfreq"] * 1000.0,
        "transition": timestamps["transition"].values,
        "stimulus_type": timestamps["type"].values,
        "test_json_index": timestamps["test_json_index"].values,
    })
    if include_event_details:
        df_meta["json_index"] = json_stimulus_indices[stimulus_indices]
        df_meta["json_timestamp_ms"] = timestamps["timestamp"].values
        df_meta["alignment_error_ms"] = alignment.residual_ms[keep]

    return mne.Epochs(
        raw,
        events=events,
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0),
        metadata=df_meta,
        preload=True,
    )
