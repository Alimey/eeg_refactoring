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

This file only orchestrates the pipeline; the actual logic lives in:
    config.py                 - all settings/constants
    utils.py                  - small generic helpers
    clock_sync.py             - PC/EEG clock alignment
    channel_utils.py          - channel-name normalization + montage
    trca_core.py              - TRCA math (fit / project / patterns)
    event_matching.py         - Steps 1-9  (JSON <-> BDF event matching)
    timing_and_conditions.py  - Steps 10-13 (timing QC, condition codes, saving)
    diagnostic_plots.py       - Step 14 (timing/structural diagnostics)
    epoching.py               - Steps 15-16 (epoch creation)
    erp_plots.py              - Step 17 (currently disabled ERP plotting)
    trca_pipeline.py          - Steps 18-20 (global TRCA fit + plots)
"""

from config import (
    OUTPUT_DIR,
    ERP_PLOT_DIR,
    MONTAGE_NAME,
    APPLY_COMMON_AVERAGE_REFERENCE,
    SAVE_PLOTS,
    RUN_TRCA,
    TRCA_N_COMPONENTS,
    TRCA_FIT_TMIN,
    TRCA_FIT_TMAX,
    TRCA_OUTPUT_DIR,
)
from utils import banner
from event_matching import (
    load_json_events,
    pair_references_with_tests,
    restore_reference_labels,
    build_stim_records,
    mark_bad_events,
    load_bdf_events,
    apply_structural_mask,
    build_metadata,
    filter_complete_pairs,
)
from timing_and_conditions import (
    align_clocks,
    apply_timing_filter,
    build_condition_codes,
    save_event_outputs,
)
# from excess.diagnostic_plots import plot_diagnostics
from epoching import prepare_raw_for_epochs, create_epochs
from erp_plots import prepare_direction_order
from trca_pipeline import (
    fit_global_trca,
    plot_global_patterns,
    plot_projection_by_direction,
    plot_projection_averaged_across_directions,
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Steps 1-5: structural cleaning of the JSON marker sequence ----
    json_all = load_json_events()
    paired_test_for_reference, unpaired_reference_indices = (
        pair_references_with_tests(json_all)
    )
    json_labeled = restore_reference_labels(
        json_all, paired_test_for_reference, unpaired_reference_indices
    )
    stim_records, original_to_stim_index = build_stim_records(json_labeled)
    bad_reasons, reason_counts = mark_bad_events(json_all, unpaired_reference_indices)

    # ---- Steps 6-9: match against the BDF, build metadata ----
    raw, montage, montage_eeg_channels, eeg_events_base = load_bdf_events(stim_records)
    keep_mask, stim_kept, eeg_events_kept = apply_structural_mask(
        stim_records, bad_reasons, original_to_stim_index, eeg_events_base
    )
    metadata = build_metadata(stim_kept, eeg_events_kept)
    metadata, eeg_events_kept = filter_complete_pairs(metadata, eeg_events_kept)

    # ---- Steps 10-13: timing QC, condition codes, save outputs ----
    metadata, clock_slope, clock_intercept = align_clocks(raw, metadata, eeg_events_kept)
    metadata, eeg_events_kept = apply_timing_filter(metadata, eeg_events_kept)
    metadata, event_id, events_conditioned, condition_counts = build_condition_codes(
        metadata, eeg_events_kept
    )
    save_event_outputs(
        metadata,
        eeg_events_kept,
        events_conditioned,
        event_id,
        stim_records,
        eeg_events_base,
        keep_mask,
        bad_reasons,
    )

    # # ---- Step 14: diagnostic plots ----
    # plot_diagnostics(metadata)

    # ---- Steps 15-16: epoch creation ----
    raw_for_epochs, resolved_channels = prepare_raw_for_epochs(raw, montage_eeg_channels)
    epochs, epochs_trca, epoch_counts_after = create_epochs(
        raw_for_epochs,
        events_conditioned,
        event_id,
        metadata,
        resolved_channels,
        montage_eeg_channels,
    )

    # ---- Step 17: direction ordering (ERP plotting itself stays disabled,
    #      exactly like in the original script) ----
    directions, all_dE = prepare_direction_order(metadata)
    # To re-enable per-direction/per-channel ERP figures:
    #   from erp_plots import plot_erp_by_direction_and_channel
    #   plot_erp_by_direction_and_channel(epochs, directions, all_dE, resolved_channels)

    # ---- Steps 18-20: one global TRCA filter, fit once, projected everywhere ----
    if RUN_TRCA:
        (
            W_global,
            eig_global,
            patterns_global,
            K_global,
            trca_directions,
            trca_dE_values,
        ) = fit_global_trca(epochs_trca, directions)

        plot_global_patterns(epochs_trca, patterns_global, K_global)
        plot_projection_by_direction(
            epochs_trca, W_global, K_global, trca_directions, trca_dE_values
        )
        plot_projection_averaged_across_directions(
            epochs_trca, W_global, K_global, trca_directions, trca_dE_values
        )

    # ---- Final summary ----
    banner("FINAL SUMMARY")

    print(f"Original JSON records                    : {len(json_all)}")
    print(f"JSON Reference/Test base markers         : {len(stim_records)}")
    print(f"EEG event_id base markers                : {len(eeg_events_base)}")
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


if __name__ == "__main__":
    main()
