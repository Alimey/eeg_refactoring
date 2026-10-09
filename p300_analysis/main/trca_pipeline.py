"""
Steps 18-20 of the pipeline: fit ONE global TRCA spatial filter on all
retained epochs, plot its forward-model topographies, then project every
direction x dE condition through that same filter (it is never refit).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

from config import (
    TRCA_N_COMPONENTS,
    TRCA_FIT_TMIN,
    TRCA_FIT_TMAX,
    TRCA_REG,
    TRCA_MIN_TRIALS,
    TRCA_PLOT_PATTERNS,
    TRCA_OUTPUT_DIR,
    TRCA_DIRECTION_DIR,
    TRCA_GLOBAL_DIR,
    TRCA_PATTERN_DIR,
    TRCA_EIGENVALUES_CSV,
    SAVE_PLOTS,
)
from utils import banner, sanitize_for_filename
from trca_core import trca_fit, trca_project_trials, get_trca_fit_data


# ======================================================================
# STEP 18 — ONE GLOBAL TRCA MODEL FOR ALL EPOCHS
# ======================================================================

def fit_global_trca(epochs_trca, directions):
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

    return (
        W_global,
        eig_global,
        patterns_global,
        K_global,
        trca_directions,
        trca_dE_values,
    )


def plot_global_patterns(epochs_trca, patterns_global, K_global):
    """
    Forward-pattern topomaps for the global TRCA filters.
    (Still part of Step 18 in the original script.)
    """
    if not TRCA_PLOT_PATTERNS:
        return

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

def plot_projection_by_direction(
    epochs_trca,
    W_global,
    K_global,
    trca_directions,
    trca_dE_values,
):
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

def plot_projection_averaged_across_directions(
    epochs_trca,
    W_global,
    K_global,
    trca_directions,
    trca_dE_values,
):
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
