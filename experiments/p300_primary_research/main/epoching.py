"""
Steps 15-16 of the pipeline: resolve ERP channel names, apply optional
common-average referencing / band-pass filtering, and create the epoched
data used for both ERP plotting and TRCA.
"""

import pandas as pd
import mne

from config import (
    ERP_CHANNELS,
    APPLY_COMMON_AVERAGE_REFERENCE,
    CAR_EXCLUDE_CHANNELS,
    L_FREQ,
    H_FREQ,
    EPOCH_TMIN,
    EPOCH_TMAX,
    BASELINE,
    REJECT_BY_ANNOTATION,
    EPOCH_COUNTS_CSV,
    SAVE_PLOTS,
)
from utils import banner
from channel_utils import resolve_channel_name


# ======================================================================
# STEP 15 — RESOLVE Oz / Cz AND OPTIONAL FILTERING
# ======================================================================

def prepare_raw_for_epochs(raw, montage_eeg_channels):
    banner("STEP 15 — PREPARE EEG FOR EPOCHING")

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

    return raw_for_epochs, resolved_channels


# ======================================================================
# STEP 16 — CREATE EPOCHS, POOLED ACROSS Reference/Test
# ======================================================================

def create_epochs(
    raw_for_epochs,
    events_conditioned,
    event_id,
    metadata,
    resolved_channels,
    montage_eeg_channels,
):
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

    return epochs, epochs_trca, epoch_counts_after
