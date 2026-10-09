"""
Steps 10-13 of the pipeline: align the PC and EEG clocks, optionally drop
events with poor timing agreement, build direction x dE condition codes,
and save every intermediate marker table/array to disk.
"""

import json

import numpy as np
import pandas as pd

from config import (
    PC_TIMESTAMP_TO_SECONDS,
    MAX_RESIDUAL_MS,
    FILTER_BY_TIMING,
    USE_AFFINE_CLOCK_FIT,
    METADATA_CSV,
    PAIRING_DEBUG_CSV,
    EVENTS_NPY,
    EVENTS_CONDITIONED_NPY,
    EVENT_ID_JSON,
)
from utils import banner, safe_direction
from clock_sync import fit_clock


# ======================================================================
# STEP 10 — TIMING ALIGNMENT / QC
# ======================================================================

def align_clocks(raw, metadata, eeg_events_kept):
    banner("STEP 10 — TIMING ALIGNMENT QC")

    eeg_time_s = (
        eeg_events_kept[:, 0].astype(float) - raw.first_samp
    ) / raw.info["sfreq"]

    pc_time_s = (
        metadata["pc_timestamp_ms"].to_numpy(dtype=float)
        * PC_TIMESTAMP_TO_SECONDS
    )

    pred_pc_time_s, residual_s, clock_slope, clock_intercept = fit_clock(
        eeg_time_s,
        pc_time_s,
    )

    residual_ms = residual_s * 1000.0

    metadata["eeg_time_s"] = eeg_time_s
    metadata["timing_residual_ms"] = residual_ms
    metadata["timing_good"] = (
        np.abs(residual_ms) <= MAX_RESIDUAL_MS
    )

    print(f"N aligned events: {len(metadata)}")
    print(f"Median |residual|: "
          f"{np.median(np.abs(residual_ms)):.3f} ms")
    print(f"Mean |residual|: "
          f"{np.mean(np.abs(residual_ms)):.3f} ms")
    print(f"95th percentile |residual|: "
          f"{np.percentile(np.abs(residual_ms), 95):.3f} ms")
    print(f"Max |residual|: "
          f"{np.max(np.abs(residual_ms)):.3f} ms")
    print(
        f"Within ±{MAX_RESIDUAL_MS:.1f} ms: "
        f"{metadata['timing_good'].sum()} / {len(metadata)}"
    )

    if USE_AFFINE_CLOCK_FIT:
        print(f"Clock scale: {clock_slope:.12f}")
        print(
            f"Approximate clock drift: "
            f"{(clock_slope - 1.0) * 1e6:.3f} ppm"
        )

    return metadata, clock_slope, clock_intercept


# ======================================================================
# STEP 11 — OPTIONAL TIMING FILTER
# ======================================================================

def apply_timing_filter(metadata, eeg_events_kept):
    banner("STEP 11 — OPTIONAL TIMING FILTER")

    if FILTER_BY_TIMING:
        timing_mask = metadata["timing_good"].to_numpy(dtype=bool)

        metadata = metadata.loc[timing_mask].reset_index(drop=True)
        eeg_events_kept = eeg_events_kept[timing_mask]

        print(
            f"FILTER_BY_TIMING=True: kept "
            f"{len(metadata)} events within ±{MAX_RESIDUAL_MS:.1f} ms"
        )
    else:
        print(
            "FILTER_BY_TIMING=False: residual threshold is diagnostic only."
        )

    return metadata, eeg_events_kept


# ======================================================================
# STEP 12 — CREATE DIRECTION × CONTRAST EVENT CODES
# ======================================================================

def build_condition_codes(metadata, eeg_events_kept):
    """
    IMPORTANT:
    Reference and Test are intentionally pooled here.

    Example:
        Reference/+a/dE=9
        Test/+a/dE=9

    both become:
        +a/dE=9

    This is possible because dE/direction for Reference were restored from
    their paired Test earlier in the pipeline.
    """
    banner("STEP 12 — CREATE DIRECTION × dE CONDITIONS")

    # Sanity check: all remaining events must have valid direction and dE.
    missing_direction = metadata["direction"].isna()
    missing_de = metadata["dE"].isna()

    if missing_direction.any() or missing_de.any():
        bad_rows = metadata[missing_direction | missing_de]
        print(bad_rows[
            ["type", "trial", "direction", "dE", "pair_id"]
        ].head(20).to_string(index=False))
        raise RuntimeError(
            "Some retained events have missing direction/dE labels. "
            "Cannot build direction × contrast epochs safely."
        )

    # Normalize dE to integer where possible.
    metadata["dE"] = metadata["dE"].astype(int)

    metadata["condition"] = metadata.apply(
        lambda row: f"{safe_direction(row['direction'])}/dE={int(row['dE'])}",
        axis=1,
    )

    conditions = sorted(metadata["condition"].unique())

    event_id = {
        condition: i + 1
        for i, condition in enumerate(conditions)
    }

    events_conditioned = eeg_events_kept.copy()
    events_conditioned[:, 2] = [
        event_id[condition]
        for condition in metadata["condition"]
    ]

    print(f"Unique direction × dE conditions: {len(event_id)}")
    print()

    condition_counts = (
        metadata
        .groupby(["direction", "dE"])
        .size()
        .rename("n_epochs")
        .reset_index()
        .sort_values(["direction", "dE"])
    )

    print("Epoch counts BEFORE MNE rejection:")
    print(condition_counts.to_string(index=False))

    return metadata, event_id, events_conditioned, condition_counts


# ======================================================================
# STEP 13 — SAVE EVENT/METADATA OUTPUTS
# ======================================================================

def save_event_outputs(
    metadata,
    eeg_events_kept,
    events_conditioned,
    event_id,
    stim_records,
    eeg_events_base,
    keep_mask,
    bad_reasons,
):
    banner("STEP 13 — SAVE EVENT TABLES / ARRAYS")

    metadata.to_csv(METADATA_CSV, index=False)
    np.save(EVENTS_NPY, eeg_events_kept)
    np.save(EVENTS_CONDITIONED_NPY, events_conditioned)

    with open(EVENT_ID_JSON, "w", encoding="utf-8") as f:
        json.dump(event_id, f, indent=2, ensure_ascii=False)

    # Debug report including all structural removals.
    debug_rows = []

    for stim_idx, rec in enumerate(stim_records):
        event = rec["event"]
        original_idx = rec["original_json_index"]

        debug_rows.append({
            "stim_sequence_index": stim_idx,
            "original_json_index": original_idx,
            "type": event.get("type"),
            "trial": event.get("trial"),
            "direction_after_restoration": event.get("direction"),
            "dE_after_restoration": event.get("dE"),
            "kept": bool(keep_mask[stim_idx]),
            "removal_reason": ";".join(
                bad_reasons.get(original_idx, [])
            ),
            "eeg_sample_before_cleaning": int(
                eeg_events_base[stim_idx, 0]
            ),
        })

    pd.DataFrame(debug_rows).to_csv(
        PAIRING_DEBUG_CSV,
        index=False,
    )

    print(f"Metadata CSV          : {METADATA_CSV}")
    print(f"Clean MNE events      : {EVENTS_NPY}")
    print(f"Direction/dE events   : {EVENTS_CONDITIONED_NPY}")
    print(f"MNE event_id mapping  : {EVENT_ID_JSON}")
    print(f"Debug pairing report  : {PAIRING_DEBUG_CSV}")
    print()
    print("BDF/EEG signal was NOT modified or saved.")
