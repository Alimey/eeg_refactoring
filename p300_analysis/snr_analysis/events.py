"""Проверка соответствия JSON и EEG и сохранение целых Reference–Test пар."""

import numpy as np
import pandas as pd

from event_filtering import filter_bad_json_events


def make_pairs(epochs, json_events):
    metadata = epochs.metadata.reset_index(drop=True)
    required = {"json_index", "stimulus_type", "direction", "dE", "eeg_time_ms"}
    if not required.issubset(metadata.columns):
        raise ValueError("Нужны эпохи person_process(..., include_event_details=True)")
    cleaned, keep = filter_bad_json_events(json_events)
    original = [i for i, e in enumerate(json_events) if e.get("type") in ("Reference", "Test")]
    clean_by_id = dict(zip(np.asarray(original)[keep], cleaned))
    duplicates = set(metadata.loc[metadata.json_index.duplicated(False), "json_index"])
    by_json, audit = {}, []
    for epoch_index, row in metadata.iterrows():
        source = clean_by_id.get(int(row.json_index))
        reason = "unpaired"
        if row.json_index in duplicates:
            reason = "duplicate_json_match"
        elif source is None:
            reason = "unmatched_json"
        elif (source["type"] != row.stimulus_type
              or source.get("direction") != row.direction
              or float(source.get("dE", np.nan)) != row.dE):
            reason = "label_mismatch"
        else:
            by_json[int(row.json_index)] = epoch_index
        audit.append({"epoch_index": epoch_index, "json_index": int(row.json_index),
                      "direction": row.direction, "dE_nominal": row.dE,
                      "status": reason})
    pairs, pending, segment = [], [], 0
    for i, event in enumerate(json_events):
        kind = event.get("type")
        if kind in ("input_start", "input_end"):
            pending = []
            segment += 1
        elif kind == "Reference" and i in clean_by_id:
            pending.append(i)
        elif kind == "Test":
            if len(pending) == 1 and pending[0] in by_json and i in by_json:
                ref, test = by_json[pending[0]], by_json[i]
                a, b = metadata.iloc[ref], metadata.iloc[test]
                if (a.direction == b.direction and a.dE == b.dE
                        and b.eeg_time_ms > a.eeg_time_ms):
                    pairs.append({"pair_id": i, "ref_epoch": ref, "test_epoch": test,
                                  "direction": b.direction, "dE_nominal": float(b.dE),
                                  "start_ms": float(a.eeg_time_ms),
                                  "end_ms": float(b.eeg_time_ms), "segment": segment})
                    audit[ref]["status"] = audit[test]["status"] = "paired"
            pending = []
    columns = ["pair_id", "ref_epoch", "test_epoch", "direction", "dE_nominal",
               "start_ms", "end_ms", "segment"]
    return pd.DataFrame(pairs, columns=columns).sort_values("start_ms").reset_index(drop=True), pd.DataFrame(audit)


def split_temporally(pairs, tmin, tmax, guard_seconds):
    """Два взаимных early/late разбиения с удалением близких обучающих пар."""
    early, late = [], []
    for _, cell in pairs.groupby(["direction", "dE_nominal"], sort=True):
        indices = cell.sort_values("start_ms").index.to_numpy()
        middle = len(indices) // 2
        early.extend(indices[:middle])
        late.extend(indices[middle:])
    splits = []
    for name, train, test in (("early_to_late", early, late), ("late_to_early", late, early)):
        train = pairs.loc[train].copy()
        test = pairs.loc[test].copy()
        if train.empty or test.empty:
            splits.append((name, train.iloc[:0], test))
            continue
        starts = test.start_ms.to_numpy() / 1000. + tmin
        ends = test.end_ms.to_numpy() / 1000. + tmax
        train_start = train.start_ms.to_numpy() / 1000. + tmin
        train_end = train.end_ms.to_numpy() / 1000. + tmax
        # Проверяется зазор между полными интервалами пар, включая края эпох.
        close = ((train_end[:, None] + guard_seconds >= starts)
                 & (train_start[:, None] - guard_seconds <= ends)).any(axis=1)
        splits.append((name, train.loc[~close], test))
    return splits


def epoch_indices(pairs):
    return np.sort(pairs[["ref_epoch", "test_epoch"]].to_numpy(dtype=int).ravel())
