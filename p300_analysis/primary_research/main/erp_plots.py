"""
Step 17: per-direction ERP plots overlaying every dE contrast.

NOTE ON THE ORIGINAL SCRIPT: in eeg_trca.py, the plotting body below was
wrapped in a triple-quoted string (`'''...'''`) and therefore never
executed — direction/dE ordering was still computed and printed (and is
reused by the TRCA steps), but no ERP figures were produced. That disabled
state is preserved here as-is: `plot_erp_by_direction_and_channel` is
defined but not called anywhere. To re-enable it, import and call it from
main.py after `create_epochs`.
"""

import matplotlib.pyplot as plt

from config import ERP_PLOT_DIR, SAVE_PLOTS
from utils import banner, resolve_direction_order


def prepare_direction_order(metadata):
    """Compute and print the direction/dE ordering used for ERP and TRCA plots."""
    banner("STEP 17 — PLOT ERP BY DIRECTION AND CONTRAST")

    ERP_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    directions, all_dE = resolve_direction_order(metadata)

    print(f"Directions: {directions}")
    print(f"dE values: {all_dE}")
    print()

    return directions, all_dE


def plot_erp_by_direction_and_channel(epochs, directions, all_dE, resolved_channels):
    """
    Create one separate figure per direction AND per channel. Each figure
    contains overlaid averages for the different dE values.

    Currently disabled (not called from main.py) — see module docstring.
    """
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
