"""
Steps 1-9 of the pipeline: build the base Reference/Test stimulus sequence
from JSON, restore Reference labels from paired Test events, flag
structurally invalid markers, load the matching BDF events, and combine
both sources into one aligned metadata table.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
import mne

from config import (
    JSON_FILE,
    BDF_FILE,
    EEG_EVENT_ID,
    STIM_TYPES,
    INPUT_TYPES,
    REMOVE_SECOND_REF_IN_TRUE_REF_REF,
    REMOVE_FIRST_STIM_AFTER_INPUT_END,
    REMOVE_UNPAIRED_REFERENCES,
    KEEP_ONLY_COMPLETE_PAIRS,
)
from utils import banner
from channel_utils import apply_standard_montage


# ======================================================================
# STEP 1 — LOAD JSON
# ======================================================================

def load_json_events():
    banner("STEP 1 — LOAD JSON")

    with open(JSON_FILE, "r", encoding="utf-8") as f:
        json_all = json.load(f)

    print(f"Total JSON records: {len(json_all)}")
    print("JSON types:")
    for key, value in Counter(e.get("type") for e in json_all).most_common():
        print(f"  {key:20s}: {value}")

    return json_all


# ======================================================================
# STEP 2 — IDENTIFY REFERENCE <-> TEST PAIRS IN ORIGINAL JSON
# ======================================================================

def pair_references_with_tests(json_all):
    """
    Pairing is done BEFORE removing anything.

    Within each uninterrupted stimulus segment:
        Reference -> Test
    is a pair.

    If there is:
        Reference -> Reference -> Test
    both References point to the same Test initially; later the SECOND
    Reference is removed because Ref->Ref has no visual transition.

    input_start/input_end break pairing. Therefore:
        Reference -> input_start ...
    leaves that Reference unpaired and it will be removed.
    """
    banner("STEP 2 — IDENTIFY REFERENCE/TEST PAIRS")

    paired_test_for_reference = {}
    pending_references = []

    for original_idx, event in enumerate(json_all):
        event_type = event.get("type")

        if event_type in INPUT_TYPES:
            # Do not pair across the input window.
            pending_references = []
            continue

        if event_type == "Reference":
            pending_references.append(original_idx)
            continue

        if event_type == "Test":
            for ref_idx in pending_references:
                paired_test_for_reference[ref_idx] = original_idx

            pending_references = []

    all_reference_indices = [
        i for i, event in enumerate(json_all)
        if event.get("type") == "Reference"
    ]

    unpaired_reference_indices = {
        i for i in all_reference_indices
        if i not in paired_test_for_reference
    }

    print(f"Reference records: {len(all_reference_indices)}")
    print(f"References with a paired Test: "
          f"{len(all_reference_indices) - len(unpaired_reference_indices)}")
    print(f"Unpaired References: {len(unpaired_reference_indices)}")

    return paired_test_for_reference, unpaired_reference_indices


# ======================================================================
# STEP 3 — RESTORE dE / direction FOR REFERENCE EVENTS
# ======================================================================

def restore_reference_labels(
    json_all,
    paired_test_for_reference,
    unpaired_reference_indices,
):
    banner("STEP 3 — RESTORE REFERENCE CONDITION LABELS")

    # Do not mutate the original loaded dictionaries.
    json_labeled = [dict(event) for event in json_all]

    n_reference_labeled = 0

    for ref_idx, test_idx in paired_test_for_reference.items():
        test_event = json_all[test_idx]

        json_labeled[ref_idx]["dE"] = test_event.get("dE")
        json_labeled[ref_idx]["direction"] = test_event.get("direction")

        # Useful bookkeeping
        json_labeled[ref_idx]["paired_test_trial"] = test_event.get("trial")
        json_labeled[ref_idx]["paired_test_original_json_index"] = test_idx

        n_reference_labeled += 1

    print(f"Reference labels restored from Test: {n_reference_labeled}")

    if unpaired_reference_indices:
        print(
            f"References without recoverable dE/direction: "
            f"{len(unpaired_reference_indices)}"
        )

    return json_labeled


# ======================================================================
# STEP 4 — BUILD THE BASE STIMULUS SEQUENCE
# ======================================================================

def build_stim_records(json_labeled):
    banner("STEP 4 — BUILD BASE STIMULUS SEQUENCE")

    stim_records = []

    for original_idx, event in enumerate(json_labeled):
        if event.get("type") in STIM_TYPES:
            stim_records.append({
                "original_json_index": original_idx,
                "event": event,
            })

    original_to_stim_index = {
        rec["original_json_index"]: stim_idx
        for stim_idx, rec in enumerate(stim_records)
    }

    print(f"Reference/Test markers in JSON: {len(stim_records)}")
    print(
        "Types:",
        dict(Counter(rec["event"]["type"] for rec in stim_records))
    )

    return stim_records, original_to_stim_index


# ======================================================================
# STEP 5 — MARK STRUCTURALLY BAD EVENTS
# ======================================================================

def mark_bad_events(json_all, unpaired_reference_indices):
    banner("STEP 5 — MARK STRUCTURALLY BAD EVENTS")

    bad_reasons = {}

    def mark_bad(original_idx, reason):
        bad_reasons.setdefault(original_idx, []).append(reason)

    # ----------------------------------------------------------------------
    # 5A. SECOND event in a TRUE adjacent Reference -> Reference
    #
    # Detect this in the ORIGINAL JSON, not after deleting input markers.
    # ----------------------------------------------------------------------
    if REMOVE_SECOND_REF_IN_TRUE_REF_REF:
        for i in range(1, len(json_all)):
            if (
                json_all[i - 1].get("type") == "Reference"
                and json_all[i].get("type") == "Reference"
            ):
                mark_bad(i, "second_reference_in_true_ref_ref")

    # ----------------------------------------------------------------------
    # 5B. First stimulus after input_end
    #
    # In this experiment these are References. Their onset is a switch from
    # the input window to the stimulus window, not the intended contrast.
    # ----------------------------------------------------------------------
    if REMOVE_FIRST_STIM_AFTER_INPUT_END:
        waiting_for_stim = False

        for i, event in enumerate(json_all):
            event_type = event.get("type")

            if event_type == "input_end":
                waiting_for_stim = True
                continue

            if waiting_for_stim and event_type in STIM_TYPES:
                mark_bad(i, "first_stim_after_input_end")
                waiting_for_stim = False

    # ----------------------------------------------------------------------
    # 5C. Reference for which no Test occurred before an input boundary
    #
    # dE/direction cannot be recovered reliably for these events.
    # ----------------------------------------------------------------------
    if REMOVE_UNPAIRED_REFERENCES:
        for i in unpaired_reference_indices:
            mark_bad(i, "unpaired_reference_no_test_before_input")

    reason_counts = Counter(
        reason
        for reasons in bad_reasons.values()
        for reason in reasons
    )

    print("Removal reasons:")
    for reason, count in reason_counts.items():
        print(f"  {reason:45s}: {count}")

    print(f"Unique structurally bad stimulus markers: {len(bad_reasons)}")

    return bad_reasons, reason_counts


# ======================================================================
# STEP 6 — LOAD BDF / EVENTS_FROM_ANNOTATIONS
# ======================================================================

def load_bdf_events(stim_records):
    banner("STEP 6 — LOAD BDF EVENTS")

    raw = mne.io.read_raw_bdf(
        BDF_FILE,
        preload=True,
        verbose="error",
    )

    # Attach standard sensor coordinates BEFORE epoching/topomap creation.
    # This also normalizes common channel labels such as Oz-A1A2 -> Oz.
    montage, montage_eeg_channels = apply_standard_montage(raw)

    raw.filter(0.5, 70)

    raw.notch_filter([50, 100, 150])

    events_all, annotation_event_id = mne.events_from_annotations(
        raw,
        event_id="auto",
        verbose=False,
    )

    print(f"Sampling frequency: {raw.info['sfreq']:.6f} Hz")
    print(f"All annotations: {len(raw.annotations)}")
    print(f"All events_from_annotations events: {len(events_all)}")

    print()
    print("Annotation mapping:")
    for description, code in annotation_event_id.items():
        print(f"  {description!r:30s} -> {code}")

    eeg_events_base = events_all[events_all[:, 2] == EEG_EVENT_ID].copy()

    print()
    print(f"EEG events with event_id={EEG_EVENT_ID}: {len(eeg_events_base)}")
    print(f"JSON Reference/Test events       : {len(stim_records)}")

    if len(eeg_events_base) != len(stim_records):
        raise RuntimeError(
            "\nCannot safely match EEG and JSON by event order.\n"
            f"EEG event_id={EEG_EVENT_ID}: {len(eeg_events_base)}\n"
            f"JSON Reference/Test: {len(stim_records)}\n"
            "The script intentionally stops rather than guessing."
        )

    print("Counts match: using exact event-order correspondence.")

    return raw, montage, montage_eeg_channels, eeg_events_base


# ======================================================================
# STEP 7 — APPLY STRUCTURAL MASK TO EEG + JSON
# ======================================================================

def apply_structural_mask(
    stim_records,
    bad_reasons,
    original_to_stim_index,
    eeg_events_base,
):
    banner("STEP 7 — APPLY THE SAME MASK TO EEG AND JSON")

    keep_mask = np.ones(len(stim_records), dtype=bool)

    for original_idx in bad_reasons:
        stim_idx = original_to_stim_index[original_idx]
        keep_mask[stim_idx] = False

    print(f"Base events: {len(keep_mask)}")
    print(f"Removed structurally: {np.sum(~keep_mask)}")
    print(f"Remaining: {np.sum(keep_mask)}")

    stim_kept = [
        rec for i, rec in enumerate(stim_records)
        if keep_mask[i]
    ]

    eeg_events_kept = eeg_events_base[keep_mask].copy()

    return keep_mask, stim_kept, eeg_events_kept


# ======================================================================
# STEP 8 — CREATE METADATA
# ======================================================================

def build_metadata(stim_kept, eeg_events_kept):
    banner("STEP 8 — CREATE ANALYSIS METADATA")

    rows = []

    for cleaned_index, (rec, eeg_event) in enumerate(
        zip(stim_kept, eeg_events_kept)
    ):
        event = rec["event"]

        rows.append({
            "clean_index": cleaned_index,
            "original_json_index": rec["original_json_index"],
            "eeg_sample": int(eeg_event[0]),
            "eeg_event_code_original": int(eeg_event[2]),
            "type": event.get("type"),
            "trial": event.get("trial"),
            "direction": event.get("direction"),
            "dE": event.get("dE"),
            "paired_test_trial": event.get(
                "paired_test_trial",
                event.get("trial") if event.get("type") == "Test" else None,
            ),
            "pc_timestamp_ms": float(event.get("timestamp")),
        })

    metadata = pd.DataFrame(rows)

    # Test events are naturally their own pair target.
    metadata.loc[
        metadata["type"] == "Test",
        "paired_test_trial"
    ] = metadata.loc[
        metadata["type"] == "Test",
        "trial"
    ]

    # A pair ID based on Test trial is convenient and stable.
    metadata["pair_id"] = metadata["paired_test_trial"].astype("Int64")

    # Mark whether both Reference and Test survived for each pair.
    pair_counts = (
        metadata
        .dropna(subset=["pair_id"])
        .groupby("pair_id")["type"]
        .agg(lambda s: set(s))
    )

    complete_pair_ids = {
        int(pair_id)
        for pair_id, types in pair_counts.items()
        if {"Reference", "Test"}.issubset(types)
    }

    metadata["pair_complete"] = metadata["pair_id"].apply(
        lambda x: False if pd.isna(x) else int(x) in complete_pair_ids
    )

    print("Remaining by type:")
    print(metadata["type"].value_counts().to_string())

    print()
    print(f"Complete Reference/Test pairs: {len(complete_pair_ids)}")
    print(
        "Events belonging to complete pairs: "
        f"{metadata['pair_complete'].sum()}"
    )

    return metadata


# ======================================================================
# STEP 9 — OPTIONAL: KEEP ONLY COMPLETE REFERENCE/TEST PAIRS
# ======================================================================

def filter_complete_pairs(metadata, eeg_events_kept):
    banner("STEP 9 — OPTIONAL COMPLETE-PAIR FILTER")

    if KEEP_ONLY_COMPLETE_PAIRS:
        pair_keep = metadata["pair_complete"].to_numpy(dtype=bool)

        metadata = metadata.loc[pair_keep].reset_index(drop=True)
        eeg_events_kept = eeg_events_kept[pair_keep]

        print("KEEP_ONLY_COMPLETE_PAIRS=True")
        print(f"Events after complete-pair filter: {len(metadata)}")
    else:
        print("KEEP_ONLY_COMPLETE_PAIRS=False")
        print("All structurally valid Test epochs are retained.")

    return metadata, eeg_events_kept
