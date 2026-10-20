"""Графики числа эпох, качества ERP и независимой проверки фильтра."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from config import CONTRASTS, DIRECTIONS
from snr_analysis.metrics import as_db


COLORS = dict(zip(CONTRASTS, plt.get_cmap("viridis")(np.linspace(.1, .9, len(CONTRASTS)))))


def panels(title, ylabel, xlabel="Averaged epochs per condition"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.88, hspace=.42, wspace=.3)
    fig.suptitle(title, fontsize=13, y=.98)
    for index, (axis, direction) in enumerate(zip(axes.flat, DIRECTIONS)):
        axis.set_title(f"Direction {direction}", loc="left", fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.25, linewidth=.6)
        axis.tick_params(labelsize=9)
        if "epochs" in xlabel.lower():
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if index % 2 == 0:
            axis.set_ylabel(ylabel, fontsize=10)
        if index >= 2:
            axis.set_xlabel(xlabel, fontsize=10)
    return fig, axes.flat


def contrast_legend(fig, frame, extras=()):
    handles = []
    for nominal, color in COLORS.items():
        values = frame.loc[frame.dE_nominal == nominal, "dE"]
        if len(values):
            handles.append(Line2D([], [], color=color, label=f"ΔE = {values.mean():.1f}", lw=2))
    fig.legend(handles=handles + list(extras), loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=4, fontsize=9, frameon=False)


def save(fig, folder, name, dpi):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=dpi)
    plt.close(fig)


def epoch_ticks(axis, values, preferred=()):
    values = np.unique(np.asarray(values, dtype=int))
    if len(values):
        regular = np.intersect1d(values, preferred)
        if len(regular):
            axis.set_xticks(regular)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))


def plot_subject(summary, examples, folder, settings):
    fixed = summary[(summary.stage == "fixed_filter") & (summary.noise_split == "random_pairs")]
    random = fixed[fixed.sampling == "random"].copy()
    random["max_latency_error_ms"] = random[["p_latency_error_abs_median", "n_latency_error_abs_median"]].max(
        axis=1, skipna=False)
    label = str(summary.recording.iloc[0])
    specs = [
        ("snr_db_median", "SNR (dB)", "snr_by_direction.png", "SNR vs epoch count"),
        ("snr_loss_db", "SNR loss (dB)", "snr_loss.png", "Loss relative to maximum balanced N"),
        ("unresolved_fraction", "Fraction without resolved signal", "unresolved_signal.png", "Unresolved signal"),
        ("both_peak_rate", "Both peaks found (fraction)", "peak_detection.png", "Peak detection"),
        ("rmse_uV_median", "ERP RMSE (µV)", "waveform_stability.png", "ERP difference from full reference"),
        ("max_latency_error_ms", "Absolute latency difference (ms)", "latency_stability.png", "Peak latency stability"),
    ]
    for column, ylabel, name, title in specs:
        fig, axes = panels(f"{label} — {title}\nFixed full-recording filter; conditional estimate", ylabel)
        for axis, direction in zip(axes, DIRECTIONS):
            for nominal, cell in random[random.direction == direction].groupby("dE_nominal"):
                cell = cell.sort_values("n")
                axis.plot(cell.n, cell[column], "o-", ms=3, color=COLORS[nominal])
                if column == "snr_db_median":
                    axis.fill_between(cell.n.to_numpy(), cell.snr_db_q05.to_numpy(),
                                      cell.snr_db_q95.to_numpy(), color=COLORS[nominal], alpha=.12)
            epoch_ticks(axis, random.loc[random.direction == direction, "n"], settings.n_values)
            if column in ("both_peak_rate", "unresolved_fraction"):
                axis.set_ylim(-.03, 1.03)
            if column == "snr_loss_db":
                axis.axhline(settings.max_loss_db, color="#888", linestyle="--", lw=1)
            if column == "max_latency_error_ms":
                axis.axhline(settings.max_latency_error_ms, color="#888", linestyle="--", lw=1)
        contrast_legend(fig, random)
        if column == "snr_db_median":
            fig.text(.5, .09, "Shading: 5–95% of resamples and splits; unresolved estimates shown separately",
                     ha="center", fontsize=8, color="#666")
        save(fig, folder, name, settings.dpi)

    fig, axes = panels(f"{label} — Chronological shortening", "SNR (dB)")
    styles = {"random": ("-", 1.), "first": ("--", 1.), "last": (":", .8)}
    for axis, direction in zip(axes, DIRECTIONS):
        for (nominal, sampling), cell in fixed[fixed.direction == direction].groupby(["dE_nominal", "sampling"]):
            cell = cell.sort_values("n")
            style, alpha = styles[sampling]
            axis.plot(cell.n, cell.snr_db_median, linestyle=style, alpha=alpha, color=COLORS[nominal])
        epoch_ticks(axis, fixed.loc[fixed.direction == direction, "n"], settings.n_values)
    contrast_legend(fig, fixed, [Line2D([], [], color="#666", ls=styles[s][0], label=s.capitalize()) for s in styles])
    save(fig, folder, "chronological_snr.png", settings.dpi)

    fig, axes = panels(f"{label} — Sensitivity to temporal split", "SNR (dB)")
    first = summary[(summary.stage == "fixed_filter") & (summary.sampling == "first")]
    for axis, direction in zip(axes, DIRECTIONS):
        for (nominal, split), cell in first[first.direction == direction].groupby(["dE_nominal", "noise_split"]):
            cell = cell.sort_values("n")
            axis.plot(cell.n, cell.snr_db_median, color=COLORS[nominal],
                      ls="-" if split == "random_pairs" else "--")
        epoch_ticks(axis, first.loc[first.direction == direction, "n"], settings.n_values)
    contrast_legend(fig, first, [Line2D([], [], color="#666", label="Random halves"),
                               Line2D([], [], color="#666", ls="--", label="Early / late halves")])
    save(fig, folder, "temporal_split_sensitivity.png", settings.dpi)

    if examples:
        weakest = min(e["dE_nominal"] for e in examples)
        curves = [e for e in examples if e["dE_nominal"] == weakest]
        counts = sorted({e["n"] for e in curves})
        count_colors = dict(zip(counts, plt.get_cmap("plasma")(np.linspace(.15, .8, len(counts)))))
        fig, axes = panels(f"{label} — Early VEP, weakest contrast, first epochs", "Amplitude (µV)", "Time (ms)")
        handles = {}
        for axis, direction in zip(axes, DIRECTIONS):
            selected = [e for e in curves if e["direction"] == direction]
            ns = sorted({e["n"] for e in selected})
            show = {ns[i] for i in (0, len(ns) // 2, len(ns) - 1)} if ns else set()
            for e in selected:
                if e["n"] in show:
                    line, = axis.plot(e["times"], e["erp"], lw=1.2, color=count_colors[e["n"]], label=f"N = {e['n']}")
                    handles[e["n"]] = line
            axis.set_xlim(-50, 250)
            axis.axvspan(*settings.signal_window_ms, color="#888", alpha=.08)
            axis.axvline(0, color="#888", lw=.7)
        fig.legend(handles=list(handles.values()), loc="lower center", ncol=4, frameon=False, fontsize=9)
        save(fig, folder, "erp_examples.png", settings.dpi)

    held = summary[(summary.stage == "held_out") & (summary.sampling == "random")
                   & (summary.noise_split == "random_pairs")]
    if not held.empty:
        for x, name, title, xlabel in (
            ("n", "held_out_averaging.png", "Held-out averaging; largest training set", "Averaged epochs per condition"),
            ("train_n", "held_out_training.png", "Training size; fixed held-out averaging N", "Training epochs per condition"),
        ):
            fig, axes = panels(f"{label} — {title}", "SNR (dB)", xlabel)
            fixed_key = "train_n" if x == "n" else "n"
            grouping = ["fold", "model_repeat", "direction", "dE_nominal"]
            selected = held[held[fixed_key] == held.groupby(grouping)[fixed_key].transform("max")]
            for axis, direction in zip(axes, DIRECTIONS):
                for (nominal, fold), cell in selected[selected.direction == direction].groupby(["dE_nominal", "fold"]):
                    values = cell.groupby(x).snr_linear_median.median()
                    axis.plot(values.index, [as_db(v) for v in values], color=COLORS[nominal],
                              ls="-" if fold == "early_to_late" else "--",
                              marker="o" if fold == "early_to_late" else "x", ms=3)
                epoch_ticks(axis, selected.loc[selected.direction == direction, x], settings.n_values)
            contrast_legend(fig, held, [Line2D([], [], color="#666", label="Train early / test late"),
                                      Line2D([], [], color="#666", ls="--", label="Train late / test early")])
            save(fig, folder, name, settings.dpi)
    else:
        for name in ("held_out_averaging.png", "held_out_training.png"):
            (Path(folder) / name).unlink(missing_ok=True)


def plot_center(summary, folder, settings):
    frame = summary[(summary.stage == "fixed_filter") & (summary.sampling == "random")
                    & (summary.noise_split == "random_pairs")]
    if frame.empty:
        return
    cohort = set(frame.recording)
    fig, axes = panels(f"Center {int(frame.center.iloc[0])} — SNR vs epoch count\n"
                       f"Fixed filters; same {len(cohort)} recordings at every group point", "SNR (dB)")
    aggregate = []
    for axis, direction in zip(axes, DIRECTIONS):
        for nominal, cell in frame[frame.direction == direction].groupby("dE_nominal"):
            common_ns = {
                n for n, group in cell.groupby("n")
                if set(group.recording) == cohort and len(group) == len(cohort)
                and np.isfinite(group.snr_linear_median).all()
            }
            for _, person in cell.groupby("recording"):
                person = person[person.n.isin(common_ns)].sort_values("n")
                axis.plot(person.n, person.snr_db_median, color=COLORS[nominal], alpha=.25, lw=.8)
            xs, ys = [], []
            for n, group in cell.groupby("n"):
                median = float(group.snr_linear_median.median())
                if n in common_ns:
                    xs.append(n)
                    ys.append(as_db(median))
                aggregate.append({"center": int(frame.center.iloc[0]), "direction": direction,
                                  "dE_nominal": nominal, "dE": group.dE.mean(), "n": n,
                                  "recordings_total": len(group),
                                  "expected_recordings": len(cohort),
                                  "included_in_group_curve": n in common_ns,
                                  "recordings_with_valid_noise": int(group.snr_linear_median.notna().sum()),
                                  "snr_linear_median": median, "snr_db_median": as_db(median),
                                  "mean_unresolved_fraction": group.unresolved_fraction.mean()})
            axis.plot(xs, ys, "o-", color=COLORS[nominal], ms=4, lw=2)
        plotted_ns = [x for line in axis.lines for x in line.get_xdata()]
        epoch_ticks(axis, plotted_ns, settings.n_values)
    contrast_legend(fig, frame, [Line2D([], [], color="#777", alpha=.3, label="Individual recordings"),
                               Line2D([], [], color="#777", lw=2, label="Median across recordings")])
    save(fig, folder, "center_snr.png", settings.dpi)
    import pandas as pd
    pd.DataFrame(aggregate).to_csv(Path(folder) / "center_summary.csv", index=False)
