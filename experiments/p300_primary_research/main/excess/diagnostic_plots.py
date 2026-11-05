"""Step 14: general diagnostic plots for the timing/structural cleaning stage."""

import numpy as np
import matplotlib.pyplot as plt

from config import (
    PC_TIMESTAMP_TO_SECONDS,
    MAX_RESIDUAL_MS,
    SAVE_PLOTS,
    PLOT_INTERVALS,
    PLOT_RESIDUALS,
    PLOT_RESIDUAL_HIST,
    PLOT_COUNTS,
)
from utils import banner


def plot_diagnostics(metadata):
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
