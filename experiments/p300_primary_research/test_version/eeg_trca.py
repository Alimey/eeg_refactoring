"""
Prepare EEG events for epoching by matching BDF annotation events to JSON markers.

Nothing is written back to the BDF/FIF.
The script only:
  1) reads the BDF;
  2) extracts events with mne.events_from_annotations();
  3) matches them 1:1 to stimulus markers from JSON;
  4) removes structurally invalid markers;
  5) restores dE/direction for Reference markers from their paired Test;
  6) creates MNE-ready events + metadata for later epoching/averaging.

Expected structure for the supplied experiment
----------------------------------------------
Original JSON:
    4305 records
Stimulus events (Reference/Test):
    4237

Structural removals:
    - second Reference in a true adjacent Reference -> Reference transition;
    - first stimulus after input_end;
    - Reference left without a Test before an input boundary.

The BDF is NOT modified and NOT saved.
"""

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from scipy.linalg import eigh


# ======================================================================
# SETTINGS
# ======================================================================

TARGET_CENTER = 1
TARGET_PERSON = 3

# 0: 0, 3
# 1: 0

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

BASE_FOLDER = Path(f"data/center_{TARGET_CENTER}/{DATA_FOLDERS_DICT[TARGET_CENTER][TARGET_PERSON]}")

JSON_FILE = BASE_FOLDER / Path("timestamps.json")
BDF_FILE = BASE_FOLDER / Path("rec.bdf")

# Numeric code produced by mne.events_from_annotations()
EEG_EVENT_ID = 1

# JSON timestamps are in milliseconds
PC_TIMESTAMP_TO_SECONDS = 1.0 / 1000.0

# Structural cleaning
REMOVE_SECOND_REF_IN_TRUE_REF_REF = True
REMOVE_FIRST_STIM_AFTER_INPUT_END = True
REMOVE_UNPAIRED_REFERENCES = True

# If True, also remove Test events whose paired Reference was removed.
# Default False:
#   keep valid Test epochs even if their Reference onset was invalid after input.
KEEP_ONLY_COMPLETE_PAIRS = False

# Timing diagnostics only.
# No markers are removed by this threshold unless FILTER_BY_TIMING=True.
MAX_RESIDUAL_MS = 50.0
FILTER_BY_TIMING = False

# Fit:
#     pc_time ~= a * eeg_time + b
# to account for clock offset + slow clock drift.
USE_AFFINE_CLOCK_FIT = True

# Outputs: only marker tables/arrays, never EEG data.
OUTPUT_DIR = Path("prepared_events")

METADATA_CSV = OUTPUT_DIR / "events_metadata.csv"
PAIRING_DEBUG_CSV = OUTPUT_DIR / "pairing_debug.csv"
EVENTS_NPY = OUTPUT_DIR / "events_clean.npy"
EVENTS_CONDITIONED_NPY = OUTPUT_DIR / "events_conditioned.npy"
EVENT_ID_JSON = OUTPUT_DIR / "event_id.json"

PLOT_INTERVALS = OUTPUT_DIR / "01_inter_event_intervals.png"
PLOT_RESIDUALS = OUTPUT_DIR / "02_pc_vs_eeg_residuals.png"
PLOT_RESIDUAL_HIST = OUTPUT_DIR / "03_residual_histogram.png"
PLOT_COUNTS = OUTPUT_DIR / "04_condition_counts.png"

# ----------------------------------------------------------------------
# EPOCH / ERP SETTINGS
# ----------------------------------------------------------------------
# Reference and Test are intentionally NOT separated at the analysis stage.
# Both receive the same direction/dE labels and are pooled into one condition.
EPOCH_TMIN = -0.2
EPOCH_TMAX = 0.8
BASELINE = (-0.2, 0.0)

# Channels to plot. The script resolves exact or case-insensitive names.
ERP_CHANNELS = ["Oz", "Cz"]

# Standard MNE montage used for sensor coordinates / TRCA topographies.
MONTAGE_NAME = "standard_1020"

# Automatically normalize common NeoRec/reference suffixes in EEG names:
#   Oz-A1A2 -> Oz
#   Cz-A1   -> Cz
# and normalize 10-20 capitalization such as Po7 -> PO7.
NORMALIZE_CHANNEL_NAMES = True

# Optional preprocessing before epoching.
# None = do not filter.
L_FREQ = None
H_FREQ = None

# Reject epochs overlapping MNE annotations marked as bad.
REJECT_BY_ANNOTATION = True

# Plot settings
ERP_PLOT_DIR = OUTPUT_DIR / "erp_direction_contrast"
EPOCH_COUNTS_CSV = OUTPUT_DIR / "epoch_counts_direction_dE.csv"

# Optional common average reference (CAR)
APPLY_COMMON_AVERAGE_REFERENCE = False
CAR_EXCLUDE_CHANNELS = ["A1", "A2"]

# TRCA
RUN_TRCA = True
TRCA_N_COMPONENTS = 4
TRCA_FIT_TMIN = 0.10
TRCA_FIT_TMAX = 0.50
TRCA_REG = 1e-6
TRCA_MIN_TRIALS = 5
TRCA_PLOT_PATTERNS = True

TRCA_OUTPUT_DIR = OUTPUT_DIR / "trca"
TRCA_DIRECTION_DIR = TRCA_OUTPUT_DIR / "by_direction"
TRCA_GLOBAL_DIR = TRCA_OUTPUT_DIR / "all_directions_average"
TRCA_PATTERN_DIR = TRCA_OUTPUT_DIR / "patterns"
TRCA_EIGENVALUES_CSV = TRCA_OUTPUT_DIR / "trca_eigenvalues.csv"

# ----------------------------------------------------------------------
# PLOT OUTPUT MODE
# ----------------------------------------------------------------------
# If False, figures are shown interactively and not saved.
SAVE_PLOTS = False


# ======================================================================
# HELPERS
# ======================================================================

STIM_TYPES = {"Reference", "Test"}
INPUT_TYPES = {"input_start", "input_end"}


def banner(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def fit_clock(eeg_t, pc_t):
    """
    Map EEG time to computer time.

    Returns
    -------
    predicted_pc_t, residual_s, slope, intercept
    """
    eeg_t = np.asarray(eeg_t, dtype=float)
    pc_t = np.asarray(pc_t, dtype=float)

    if USE_AFFINE_CLOCK_FIT:
        x = eeg_t - eeg_t[0]
        y = pc_t - pc_t[0]

        slope, local_intercept = np.polyfit(x, y, 1)
        predicted = pc_t[0] + slope * x + local_intercept

        intercept = (
            pc_t[0]
            + local_intercept
            - slope * eeg_t[0]
        )
    else:
        slope = 1.0
        intercept = float(np.median(pc_t - eeg_t))
        predicted = eeg_t + intercept

    residual = pc_t - predicted
    return predicted, residual, float(slope), float(intercept)


def safe_direction(direction):
    """Make a clean string for event names."""
    if direction is None:
        return "unknown"
    return str(direction)


def trca_patterns(epochs_data, W):
    """Forward patterns by regression; returns (n_channels, n_components)."""
    X = np.asarray(epochs_data, dtype=float)
    n_trials, n_channels, _ = X.shape
    patterns = np.zeros((n_channels, W.shape[1]), dtype=float)

    for c in range(W.shape[1]):
        w = W[:, c]
        num = np.zeros(n_channels, dtype=float)
        den = 0.0
        for k in range(n_trials):
            Xk = X[k]
            yk = w @ Xk
            num += Xk @ yk
            den += float(yk @ yk)
        if den > 0:
            patterns[:, c] = num / den
    return patterns


def trca_fit(epochs_data, reg=TRCA_REG, n_components=None):
    """
    Fit TRCA: S w = lambda Q w.

    Uses S = (sum_i Xi)(sum_i Xi).T - Q, which is algebraically identical
    to sum_{i != j} Xi Xj.T but avoids the O(n_trials^2) loop.
    """
    X = np.asarray(epochs_data, dtype=float)
    if X.ndim != 3:
        raise ValueError("TRCA input must be (n_trials, n_channels, n_times)")

    n_trials, n_channels, _ = X.shape
    if n_trials < 2:
        raise ValueError("TRCA requires at least 2 trials")

    # Same centering convention as the previous TRCA script.
    Xc = X - X.mean(axis=2, keepdims=True)

    Q = np.einsum("tcn,tdn->cd", Xc, Xc, optimize=True)
    Xsum = Xc.sum(axis=0)
    S = Xsum @ Xsum.T - Q

    q_scale = np.trace(Q) / max(n_channels, 1)
    if not np.isfinite(q_scale) or q_scale <= 0:
        q_scale = 1.0
    Q_reg = Q + reg * q_scale * np.eye(n_channels)

    eigenvalues, eigenvectors = eigh(S, Q_reg)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.real(eigenvalues[order])
    W = np.real(eigenvectors[:, order])

    if n_components is None:
        n_components = n_channels
    n_components = min(int(n_components), n_channels)

    W = W[:, :n_components]
    eigenvalues = eigenvalues[:n_components]

    # Fix arbitrary filter scale.
    norms = np.linalg.norm(W, axis=0)
    norms[norms == 0] = 1.0
    W = W / norms

    patterns = trca_patterns(X, W)

    # Fix arbitrary sign using the strongest forward-pattern sensor.
    for c in range(n_components):
        p = patterns[:, c]
        if np.allclose(p, 0):
            continue
        imax = int(np.argmax(np.abs(p)))
        if p[imax] < 0:
            W[:, c] *= -1
            patterns[:, c] *= -1

    return W, eigenvalues, patterns


def trca_project_trials(epochs_data, W):
    """Project to shape (n_trials, n_components, n_times)."""
    X = np.asarray(epochs_data, dtype=float)
    return np.einsum("kc,tkn->tcn", W, X, optimize=True)


def get_trca_fit_data(epochs_obj):
    mask = (
        (epochs_obj.times >= TRCA_FIT_TMIN)
        & (epochs_obj.times <= TRCA_FIT_TMAX)
    )
    if not np.any(mask):
        raise RuntimeError(
            "TRCA fit window does not overlap the epoch time interval"
        )
    return epochs_obj.get_data()[:, :, mask]


def sanitize_for_filename(value):
    return (
        str(value)
        .replace("+", "plus")
        .replace("-", "minus")
        .replace("/", "_")
        .replace(" ", "_")
    )



def normalize_eeg_channel_name(name):
    """
    Convert common acquisition/reference channel labels to MNE 10-20 names.

    Examples
    --------
    Oz-A1A2 -> Oz
    Cz-A1   -> Cz
    Po7     -> PO7
    Cp3     -> CP3
    Fc1     -> FC1
    """
    base = str(name)

    # Remove common reference suffixes.
    for suffix in ("-A1A2", "-A1", "-A2"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break

    # Normalize common MNE capitalization.
    prefix_map = {
        "Po": "PO",
        "Cp": "CP",
        "Fc": "FC",
        "Ft": "FT",
        "Tp": "TP",
        "Af": "AF",
    }

    for old, new in prefix_map.items():
        if base.startswith(old):
            base = new + base[len(old):]
            break

    return base


def apply_standard_montage(raw_obj):
    """
    Normalize channel names and attach a standard MNE montage.

    Returns
    -------
    montage : mne.channels.DigMontage
    montage_eeg_channels : list of str
        EEG channels from raw that have coordinates in the montage.
    """
    if NORMALIZE_CHANNEL_NAMES:
        rename_map = {}

        existing = set(raw_obj.ch_names)

        for old_name in raw_obj.ch_names:
            new_name = normalize_eeg_channel_name(old_name)

            if new_name == old_name:
                continue

            # Avoid accidental duplicate names.
            if new_name in existing and new_name != old_name:
                print(
                    f"WARNING: not renaming {old_name!r} -> {new_name!r} "
                    "because the target name already exists."
                )
                continue

            rename_map[old_name] = new_name
            existing.discard(old_name)
            existing.add(new_name)

        if rename_map:
            print("Renaming channels for standard montage:")
            for old_name, new_name in rename_map.items():
                print(f"  {old_name} -> {new_name}")

            raw_obj.rename_channels(rename_map)

    montage = mne.channels.make_standard_montage(MONTAGE_NAME)

    # Attach positions for all recognized standard channels.
    raw_obj.set_montage(
        montage,
        match_case=False,
        on_missing="ignore",
        verbose=False,
    )

    montage_names_lower = {
        ch.lower(): ch
        for ch in montage.ch_names
    }

    eeg_picks = mne.pick_types(
        raw_obj.info,
        eeg=True,
        meg=False,
        exclude=[],
    )

    montage_eeg_channels = [
        raw_obj.ch_names[p]
        for p in eeg_picks
        if raw_obj.ch_names[p].lower() in montage_names_lower
    ]

    print()
    print(f"Standard montage applied: {MONTAGE_NAME}")
    print(
        f"EEG channels with montage coordinates: "
        f"{len(montage_eeg_channels)}"
    )

    unmatched_eeg = [
        raw_obj.ch_names[p]
        for p in eeg_picks
        if raw_obj.ch_names[p].lower() not in montage_names_lower
    ]

    if unmatched_eeg:
        print(
            "EEG-like channels excluded from TRCA topography because "
            "they have no standard montage coordinate:"
        )
        print("  " + ", ".join(unmatched_eeg))

    if len(montage_eeg_channels) < 2:
        raise RuntimeError(
            "Too few EEG channels matched the standard montage. "
            "Check channel names / NORMALIZE_CHANNEL_NAMES."
        )

    return montage, montage_eeg_channels


# ======================================================================
# STEP 1 — LOAD JSON
# ======================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

banner("STEP 1 — LOAD JSON")

with open(JSON_FILE, "r", encoding="utf-8") as f:
    json_all = json.load(f)

print(f"Total JSON records: {len(json_all)}")
print("JSON types:")
for key, value in Counter(e.get("type") for e in json_all).most_common():
    print(f"  {key:20s}: {value}")


# ======================================================================
# STEP 2 — IDENTIFY REFERENCE <-> TEST PAIRS IN ORIGINAL JSON
# ======================================================================

banner("STEP 2 — IDENTIFY REFERENCE/TEST PAIRS")

# Pairing is done BEFORE removing anything.
#
# Within each uninterrupted stimulus segment:
#   Reference -> Test
# is a pair.
#
# If there is:
#   Reference -> Reference -> Test
# both References point to the same Test initially; later the SECOND
# Reference is removed because Ref->Ref has no visual transition.
#
# input_start/input_end break pairing. Therefore:
#   Reference -> input_start ...
# leaves that Reference unpaired and it will be removed.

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


# ======================================================================
# STEP 3 — RESTORE dE / direction FOR REFERENCE EVENTS
# ======================================================================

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


# ======================================================================
# STEP 4 — BUILD THE BASE STIMULUS SEQUENCE
# ======================================================================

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


# ======================================================================
# STEP 5 — MARK STRUCTURALLY BAD EVENTS
# ======================================================================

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


# ======================================================================
# STEP 6 — LOAD BDF / EVENTS_FROM_ANNOTATIONS
# ======================================================================

banner("STEP 6 — LOAD BDF EVENTS")

raw = mne.io.read_raw_bdf(
    BDF_FILE,
    preload=True,
    verbose="error",
)

# Attach standard sensor coordinates BEFORE epoching/topomap creation.
# This also normalizes common channel labels such as Oz-A1A2 -> Oz.
montage, montage_eeg_channels = apply_standard_montage(raw)

raw.filter(0.5,70)

raw.notch_filter([50,100,150])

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


# ======================================================================
# STEP 7 — APPLY STRUCTURAL MASK TO EEG + JSON
# ======================================================================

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


# ======================================================================
# STEP 8 — CREATE METADATA
# ======================================================================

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


# ======================================================================
# STEP 9 — OPTIONAL: KEEP ONLY COMPLETE REFERENCE/TEST PAIRS
# ======================================================================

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


# ======================================================================
# STEP 10 — TIMING ALIGNMENT / QC
# ======================================================================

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


# ======================================================================
# STEP 11 — OPTIONAL TIMING FILTER
# ======================================================================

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


# ======================================================================
# STEP 12 — CREATE DIRECTION × CONTRAST EVENT CODES
# ======================================================================

banner("STEP 12 — CREATE DIRECTION × dE CONDITIONS")

# IMPORTANT:
# Reference and Test are intentionally pooled here.
#
# Example:
#   Reference/+a/dE=9
#   Test/+a/dE=9
#
# both become:
#   +a/dE=9
#
# This is possible because dE/direction for Reference were restored from
# their paired Test earlier in the pipeline.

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


# ======================================================================
# STEP 13 — SAVE EVENT/METADATA OUTPUTS
# ======================================================================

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


# ======================================================================
# STEP 14 — GENERAL DIAGNOSTIC PLOTS
# ======================================================================

banner("STEP 14 — GENERAL DIAGNOSTIC PLOTS")

# 1. Inter-event intervals: PC vs EEG
if len(metadata) > 1:
    pc_dt = np.diff(
        metadata["pc_timestamp_ms"].to_numpy(float)
        * PC_TIMESTAMP_TO_SECONDS
    )
    eeg_dt = np.diff(
        metadata["eeg_time_s"].to_numpy(float)
    )

    x = np.arange(1, len(metadata))

    plt.figure(figsize=(15, 6))
    plt.plot(x, pc_dt, linewidth=0.8, label="Computer JSON")
    plt.plot(x, eeg_dt, linewidth=0.8, label="EEG annotations")
    plt.xlabel("Neighboring retained event pair index")
    plt.ylabel("Δt, seconds")
    plt.title("Inter-event intervals after structural cleaning")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    if SAVE_PLOTS:
        plt.savefig(PLOT_INTERVALS, dpi=160)
        plt.close()
    else:
        plt.show()

# 2. Timing residuals
plt.figure(figsize=(15, 6))
plt.scatter(
    np.arange(len(metadata)),
    metadata["timing_residual_ms"],
    s=8,
)
plt.axhline(MAX_RESIDUAL_MS, linestyle="--")
plt.axhline(-MAX_RESIDUAL_MS, linestyle="--")
plt.xlabel("Retained event index")
plt.ylabel("PC - fitted EEG time, ms")
plt.title("JSON vs EEG timing residual")
plt.grid(True, alpha=0.25)
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(PLOT_RESIDUALS, dpi=160)
    plt.close()
else:
    plt.show()

# 3. Residual histogram
plt.figure(figsize=(10, 6))
plt.hist(metadata["timing_residual_ms"], bins=100)
plt.axvline(MAX_RESIDUAL_MS, linestyle="--")
plt.axvline(-MAX_RESIDUAL_MS, linestyle="--")
plt.xlabel("Timing residual, ms")
plt.ylabel("Count")
plt.title("Distribution of JSON–EEG timing residuals")
plt.grid(True, alpha=0.25)
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(PLOT_RESIDUAL_HIST, dpi=160)
    plt.close()
else:
    plt.show()

# 4. Direction × dE counts
counts_for_plot = (
    metadata
    .groupby(["direction", "dE"])
    .size()
    .rename("count")
    .reset_index()
)
counts_for_plot["label"] = (
    counts_for_plot["direction"].astype(str)
    + " / dE="
    + counts_for_plot["dE"].astype(str)
)

plt.figure(figsize=(12, max(6, 0.3 * len(counts_for_plot))))
plt.barh(
    counts_for_plot["label"],
    counts_for_plot["count"],
)
plt.xlabel("Number of retained events")
plt.ylabel("Direction / contrast")
plt.title("Retained epochs by direction and contrast")
plt.grid(True, axis="x", alpha=0.25)
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(PLOT_COUNTS, dpi=160)
    plt.close()
else:
    plt.show()

print("General plots:")
if not SAVE_PLOTS:
    print("  Figures will be shown interactively and not saved.")
print(f"  {PLOT_INTERVALS}")
print(f"  {PLOT_RESIDUALS}")
print(f"  {PLOT_RESIDUAL_HIST}")
print(f"  {PLOT_COUNTS}")


# ======================================================================
# STEP 15 — RESOLVE Oz / Cz AND OPTIONAL FILTERING
# ======================================================================

banner("STEP 15 — PREPARE EEG FOR EPOCHING")


def resolve_channel_name(raw_obj, requested_name):
    """
    Resolve channel name exactly first, then case-insensitively.
    """
    if requested_name in raw_obj.ch_names:
        return requested_name

    lower_map = {
        ch.lower(): ch
        for ch in raw_obj.ch_names
    }

    if requested_name.lower() in lower_map:
        return lower_map[requested_name.lower()]

    raise RuntimeError(
        f"Channel {requested_name!r} was not found in the BDF. "
        f"Available channels include: {raw_obj.ch_names}"
    )


resolved_channels = [
    resolve_channel_name(raw, ch)
    for ch in ERP_CHANNELS
]

print("ERP channels:")
for requested, resolved in zip(ERP_CHANNELS, resolved_channels):
    print(f"  {requested!r} -> {resolved!r}")

# Use a copy for all analysis preprocessing.
# The original BDF on disk is never modified.
raw_for_epochs = raw.copy()

# Optional common average reference.
if APPLY_COMMON_AVERAGE_REFERENCE:
    # Use only scalp EEG channels with valid standard-montage coordinates.
    eeg_channels = list(montage_eeg_channels)
    exclude_lower = {ch.lower() for ch in CAR_EXCLUDE_CHANNELS}
    car_channels = [
        ch for ch in eeg_channels
        if ch.lower() not in exclude_lower
    ]

    if len(car_channels) < 2:
        raise RuntimeError(
            f"Too few EEG channels for CAR: {car_channels}"
        )

    raw_for_epochs.set_eeg_reference(
        ref_channels=car_channels,
        projection=False,
        verbose=False,
    )
    print(
        f"Common average reference: ON "
        f"({len(car_channels)} channels in reference pool)"
    )
else:
    print("Common average reference: OFF")

if L_FREQ is not None or H_FREQ is not None:
    print()
    print(
        f"Additional filtering for ERP/TRCA analysis: "
        f"l_freq={L_FREQ}, h_freq={H_FREQ}"
    )

    raw_for_epochs.load_data()
    raw_for_epochs.filter(
        l_freq=L_FREQ,
        h_freq=H_FREQ,
        picks="eeg",
        verbose=False,
    )
else:
    print("No additional EEG filtering requested.")


# ======================================================================
# STEP 16 — CREATE EPOCHS, POOLED ACROSS Reference/Test
# ======================================================================

banner("STEP 16 — CREATE EPOCHS")

# metadata row order is exactly the same as events_conditioned row order.
#
# epochs: only Oz/Cz, for conventional ERP plots.
# epochs_trca: scalp EEG channels with standard-montage coordinates, for TRCA.
epochs = mne.Epochs(
    raw_for_epochs,
    events=events_conditioned,
    event_id=event_id,
    tmin=EPOCH_TMIN,
    tmax=EPOCH_TMAX,
    baseline=BASELINE,
    picks=resolved_channels,
    preload=True,
    reject_by_annotation=REJECT_BY_ANNOTATION,
    metadata=metadata,
    verbose=False,
)

epochs_trca = mne.Epochs(
    raw_for_epochs,
    events=events_conditioned,
    event_id=event_id,
    tmin=EPOCH_TMIN,
    tmax=EPOCH_TMAX,
    baseline=BASELINE,
    picks=montage_eeg_channels,
    preload=True,
    reject_by_annotation=REJECT_BY_ANNOTATION,
    metadata=metadata,
    verbose=False,
)

print(f"Epoch window: {EPOCH_TMIN:.3f} .. {EPOCH_TMAX:.3f} s")
print(f"Baseline: {BASELINE}")
print(f"Epochs requested: {len(events_conditioned)}")
print(f"ERP epochs retained by MNE: {len(epochs)}")
print(f"TRCA epochs retained by MNE: {len(epochs_trca)}")
print(f"TRCA EEG channels: {len(epochs_trca.ch_names)}")

# Counts AFTER MNE epoch rejection.
epoch_rows = []

for direction in sorted(metadata["direction"].dropna().unique()):
    dE_values = sorted(
        metadata.loc[
            metadata["direction"] == direction,
            "dE"
        ].dropna().astype(int).unique()
    )

    for dE in dE_values:
        condition = f"{direction}/dE={dE}"

        if condition not in epochs.event_id:
            n = 0
        else:
            n = len(epochs[condition])

        epoch_rows.append({
            "direction": direction,
            "dE": int(dE),
            "n_epochs": int(n),
        })

epoch_counts_after = pd.DataFrame(epoch_rows)
epoch_counts_after.to_csv(EPOCH_COUNTS_CSV, index=False)

print()
print("Epoch counts AFTER MNE rejection:")
print(epoch_counts_after.to_string(index=False))
print()
print(f"Saved epoch counts: {EPOCH_COUNTS_CSV}")
if not SAVE_PLOTS:
    print("ERP/TRCA figures are shown only; plot files are not written.")


# ======================================================================
# STEP 17 — ERP PLOTS: EACH DIRECTION, ALL dE OVERLAID
# ======================================================================

banner("STEP 17 — PLOT ERP BY DIRECTION AND CONTRAST")

ERP_PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Preserve a useful, explicit direction order if these labels exist.
preferred_direction_order = ["+a", "+b", "-a", "-b"]
available_directions = set(
    metadata["direction"].dropna().astype(str).unique()
)

directions = [
    d for d in preferred_direction_order
    if d in available_directions
]

# Include any unexpected labels too.
directions += sorted(
    available_directions - set(directions)
)

all_dE = sorted(
    metadata["dE"].dropna().astype(int).unique()
)

print(f"Directions: {directions}")
print(f"dE values: {all_dE}")
print()
'''
# Create one separate figure per direction AND per channel.
# Each figure contains overlaid averages for the different dE values.
for direction in directions:
    for channel in resolved_channels:

        plt.figure(figsize=(10, 6))

        plotted_anything = False

        for dE in all_dE:
            condition = f"{direction}/dE={dE}"

            if condition not in epochs.event_id:
                continue

            condition_epochs = epochs[condition]

            if len(condition_epochs) == 0:
                continue

            evoked = condition_epochs.average()

            ch_idx = evoked.ch_names.index(channel)

            # MNE EEG data are stored in volts -> convert to µV.
            y_uv = evoked.data[ch_idx] * 1e6

            plt.plot(
                evoked.times,
                y_uv,
                linewidth=1.5,
                label=f"dE={dE} (n={len(condition_epochs)})",
            )

            plotted_anything = True

        if not plotted_anything:
            plt.close()
            print(
                f"Skipping {direction}, {channel}: "
                "no retained epochs."
            )
            continue

        plt.axvline(0.0, linestyle="--", linewidth=1.0)
        plt.axhline(0.0, linestyle=":", linewidth=0.8)

        plt.xlabel("Time, s")
        plt.ylabel("Amplitude, µV")
        plt.title(
            f"ERP at {channel}: direction {direction}\n"
            f"Reference + Test pooled"
        )
        plt.legend(title="Contrast")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()

        # Make filename safe on all operating systems.
        direction_for_file = (
            direction
            .replace("+", "plus")
            .replace("-", "minus")
        )

        plot_path = (
            ERP_PLOT_DIR
            / f"ERP_{channel}_direction_{direction_for_file}.png"
        )

        if SAVE_PLOTS:
            plt.savefig(plot_path, dpi=180)
            plt.close()
        else:
            plt.show()

        print(f"Saved: {plot_path}")

'''

# ======================================================================
# STEP 18 — ONE GLOBAL TRCA MODEL FOR ALL EPOCHS
# ======================================================================

if RUN_TRCA:
    banner("STEP 18 — FIT ONE GLOBAL TRCA MODEL")

    TRCA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TRCA_DIRECTION_DIR.mkdir(parents=True, exist_ok=True)
    TRCA_GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    TRCA_PATTERN_DIR.mkdir(parents=True, exist_ok=True)

    trca_directions = [
        d for d in directions
        if d in set(epochs_trca.metadata["direction"].astype(str))
    ]
    trca_dE_values = sorted(
        epochs_trca.metadata["dE"].dropna().astype(int).unique()
    )

    print(f"TRCA training epochs: {len(epochs_trca)}")
    print(f"TRCA EEG channels: {len(epochs_trca.ch_names)}")
    print(f"TRCA fit window: {TRCA_FIT_TMIN:.3f} .. {TRCA_FIT_TMAX:.3f} s")
    print(f"TRCA first K components: {TRCA_N_COMPONENTS}")
    print("TRCA fitting scope: ONE GLOBAL FILTER on ALL retained epochs")
    print(f"Directions used later for projection: {trca_directions}")
    print(f"dE values used later for projection: {trca_dE_values}")

    if len(epochs_trca) < TRCA_MIN_TRIALS:
        raise RuntimeError(
            f"Not enough epochs for global TRCA: {len(epochs_trca)}"
        )

    # --------------------------------------------------------------
    # IMPORTANT:
    # Fit TRCA ONCE using ALL retained epochs, independent of
    # direction and dE. W_global is NEVER refit below.
    # --------------------------------------------------------------
    X_global_fit = get_trca_fit_data(epochs_trca)
    K_global = min(TRCA_N_COMPONENTS, X_global_fit.shape[1])

    W_global, eig_global, patterns_global = trca_fit(
        X_global_fit,
        reg=TRCA_REG,
        n_components=K_global,
    )

    print()
    print("GLOBAL TRCA fitted ONCE on all retained epochs.")
    print(f"Global eigenvalues: {eig_global[:K_global]}")

    pd.DataFrame({
        "component": np.arange(1, K_global + 1),
        "eigenvalue": eig_global[:K_global],
        "n_training_epochs": len(epochs_trca),
        "training_scope": "ALL directions + ALL dE",
    }).to_csv(
        TRCA_EIGENVALUES_CSV,
        index=False,
    )

    print(f"Saved global TRCA eigenvalues: {TRCA_EIGENVALUES_CSV}")

    # --------------------------------------------------------------
    # Forward-pattern topomaps for THE SAME global filters.
    # --------------------------------------------------------------
    if TRCA_PLOT_PATTERNS:
        for c in range(K_global):
            pattern = patterns_global[:, c]
            vmax = np.max(np.abs(pattern))

            if not np.isfinite(vmax) or vmax == 0:
                continue

            
            fig, ax = plt.subplots(figsize=(7, 6))
            mne.viz.plot_topomap(
                pattern,
                epochs_trca.info,
                axes=ax,
                show=False,
                contours=0,
                vlim=(-vmax, vmax),
            )
            ax.set_title(
                f"Global TRCA pattern, component {c + 1}"
            )
            fig.tight_layout()

            if SAVE_PLOTS:
                fig.savefig(
                    TRCA_PATTERN_DIR
                    / f"TRCA_pattern_global_component_{c + 1}.png",
                    dpi=180,
                )
                plt.close(fig)
            else:
                plt.show()
            


# ======================================================================
# STEP 19 — APPLY THE SAME GLOBAL TRCA FILTER BY DIRECTION × dE
# ======================================================================

if RUN_TRCA:
    banner("STEP 19 — PROJECT DIRECTION × dE THROUGH GLOBAL TRCA")

    # --------------------------------------------------------------
    # For each direction, make K plots.
    # Each plot overlays dE curves, but EVERY curve uses exactly the
    # same W_global learned above from the full data set.
    # --------------------------------------------------------------
    for direction in trca_directions:
        print(f"Projecting direction {direction} through GLOBAL W...")

        for c in range(K_global):
            plt.figure(figsize=(10, 6))
            plotted = False

            for dE in trca_dE_values:
                condition = f"{direction}/dE={dE}"

                if condition not in epochs_trca.event_id:
                    continue

                cond_epochs = epochs_trca[condition]
                if len(cond_epochs) == 0:
                    continue

                # NO fitting here: projection only.
                proj = trca_project_trials(
                    cond_epochs.get_data(),
                    W_global,
                )

                y = proj[:, c, :].mean(axis=0) * 1e6

                plt.plot(
                    cond_epochs.times,
                    y,
                    linewidth=1.5,
                    label=f"dE={dE} (n={len(cond_epochs)})",
                )
                plotted = True

            if not plotted:
                plt.close()
                continue

            plt.axvline(0, linestyle="--", linewidth=1)
            plt.axhline(0, linestyle=":", linewidth=0.8)
            plt.xlabel("Time, s")
            plt.ylabel("Global TRCA projection, µV (unit-norm filter)")
            plt.title(
                f"Global TRCA component {c + 1}, direction {direction}\n"
                "Same global spatial filter for every direction and contrast"
            )
            plt.legend(title="Contrast")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()

            path = (
                TRCA_DIRECTION_DIR
                / (
                    f"GLOBAL_TRCA_direction_{sanitize_for_filename(direction)}"
                    f"_component_{c + 1}.png"
                )
            )
            if SAVE_PLOTS:
                plt.savefig(path, dpi=180)
                plt.close()
            else:
                plt.show()
            print(f"Plotted: {path.name}")


# ======================================================================
# STEP 20 — APPLY GLOBAL TRCA: AVERAGE EACH dE ACROSS DIRECTIONS
# ======================================================================

if RUN_TRCA:
    banner("STEP 20 — GLOBAL TRCA / dE AVERAGED ACROSS DIRECTIONS")

    # For each dE and component:
    #   1) project every direction through W_global;
    #   2) average trials within that direction;
    #   3) average the direction means equally.
    #
    # Thus directions with slightly more epochs do not dominate.
    for c in range(K_global):
        plt.figure(figsize=(10, 6))
        plotted = False

        for dE in trca_dE_values:
            direction_means = []
            n_trials = 0
            n_dirs = 0
            times = None

            for direction in trca_directions:
                condition = f"{direction}/dE={dE}"

                if condition not in epochs_trca.event_id:
                    continue

                cond_epochs = epochs_trca[condition]
                if len(cond_epochs) == 0:
                    continue

                # Again: projection only, NEVER refit TRCA.
                proj = trca_project_trials(
                    cond_epochs.get_data(),
                    W_global,
                )

                direction_means.append(
                    proj[:, c, :].mean(axis=0)
                )
                n_trials += len(cond_epochs)
                n_dirs += 1
                times = cond_epochs.times

            if not direction_means:
                continue

            y = np.mean(direction_means, axis=0) * 1e6

            plt.plot(
                times,
                y,
                linewidth=1.7,
                label=(
                    f"dE={dE} "
                    f"(dirs={n_dirs}, trials={n_trials})"
                ),
            )
            plotted = True

        if not plotted:
            plt.close()
            continue

        plt.axvline(0, linestyle="--", linewidth=1)
        plt.axhline(0, linestyle=":", linewidth=0.8)
        plt.xlabel("Time, s")
        plt.ylabel("Global TRCA projection, µV (unit-norm filter)")
        plt.title(
            f"Global TRCA component {c + 1}\n"
            "Contrast curves averaged equally across directions"
        )
        plt.legend(title="Contrast")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()

        path = (
            TRCA_GLOBAL_DIR
            / f"GLOBAL_TRCA_all_directions_component_{c + 1}.png"
        )
        if SAVE_PLOTS:
            plt.savefig(path, dpi=180)
            plt.close()
        else:
            plt.show()
        print(f"Plotted: {path.name}")

# ======================================================================
# FINAL SUMMARY
# ======================================================================

banner("FINAL SUMMARY")

print(f"Original JSON records                    : {len(json_all)}")
print(f"JSON Reference/Test base markers         : {len(stim_records)}")
print(f"EEG event_id={EEG_EVENT_ID} base markers            : {len(eeg_events_base)}")
print()
print(
    "True Ref->Ref second References removed : "
    f"{reason_counts['second_reference_in_true_ref_ref']}"
)
print(
    "First stimulus after input_end removed  : "
    f"{reason_counts['first_stim_after_input_end']}"
)
print(
    "Unpaired References removed             : "
    f"{reason_counts['unpaired_reference_no_test_before_input']}"
)
print(f"Unique structural removals               : {len(bad_reasons)}")
print()
print(f"Events entering epoch creation           : {len(events_conditioned)}")
print(f"Epochs retained by MNE                   : {len(epochs)}")
print()
print("Reference and Test were POOLED for ERP analysis.")
print("Grouping variables:")
print("  1) direction")
print("  2) dE")
print()
print(f"ERP channels: {resolved_channels}")
print(f"Standard montage: {MONTAGE_NAME}")
print(f"TRCA montage EEG channels: {len(montage_eeg_channels)}")
print(f"ERP plots directory: {ERP_PLOT_DIR.resolve()}")
print()
print(
    f"Common average reference: "
    f"{'ON' if APPLY_COMMON_AVERAGE_REFERENCE else 'OFF'}"
)
print(f"Plot saving: {'ON' if SAVE_PLOTS else 'OFF (show only)'}")
print(f"TRCA: {'ON' if RUN_TRCA else 'OFF'}")
if RUN_TRCA:
    print(f"TRCA first K components: {TRCA_N_COMPONENTS}")
    print(
        f"TRCA fit window: "
        f"{TRCA_FIT_TMIN:.3f} .. {TRCA_FIT_TMAX:.3f} s"
    )
    print(f"TRCA output directory: {TRCA_OUTPUT_DIR.resolve()}")
print()
print("BDF/EEG file was NOT modified or saved.")
