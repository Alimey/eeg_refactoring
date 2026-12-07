"""Compare P100 across alpha phases measured on individual CAR EEG channels."""

import argparse
import json
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config
from analysis_scope import TRANSITION_TITLES, transition_mode
from experiments.alpha_phase import settings
from experiments.alpha_phase.alpha import (
    ALPHA_PEAK_SEARCH_HZ, PHASE_HALF_BANDWIDTH_HZ, alpha_analytic,
    find_bad_intervals, phase_at_events, read_eeg,
)
from experiments.alpha_phase.analysis import PHASE_CENTERS, summarize
from experiments.alpha_phase.main import (
    annotate_bad_intervals, bdf_path, compare_phases, plot_waveforms, prepare_p100,
)


def analyze_recording(args, recording):
    raw = read_eeg(bdf_path(args.center, recording))
    intervals = find_bad_intervals(raw)
    annotate_bad_intervals(raw, intervals)
    raw.set_eeg_reference("average", projection=False)
    sfreq = raw.info["sfreq"]
    first_sample = raw.first_samp
    channels = {
        channel: alpha_analytic(raw.get_data(picks=[channel], reject_by_annotation="NaN")[0], sfreq)
        for channel in args.channel
    }
    del raw

    epochs, times, projected, amplitude, p100 = prepare_p100(args, recording, intervals, car=True)
    if not np.isclose(sfreq, epochs.info["sfreq"], rtol=0, atol=1e-9):
        raise ValueError(f"{recording}: phase and epoch sampling frequencies differ.")
    for (channel, (analytic, peak, band)), latency in product(channels.items(), args.latency):
        phase, envelope, delay = phase_at_events(analytic, epochs.events[:, 0], first_sample, sfreq, latency)
        trials, rows, waves, scale = compare_phases(args, epochs, times, projected, amplitude, phase, envelope)
        tags = dict(recording=recording, channel=channel, latency_ms=latency)
        parameters = dict(**tags, alpha_peak_hz=peak, phase_band_hz=band,
                          actual_latency_ms=1000 * delay / sfreq, p1_scale=scale,
                          bad_intervals_seconds=intervals, **p100)
        yield trials.assign(**tags), [dict(**row, **tags) for row in rows], waves, parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", type=int, required=True, choices=sorted(config.DATA_FOLDERS_DICT))
    parser.add_argument("--recording", action="append", required=True)
    parser.add_argument("--channel", action="append", choices=["O1", "O2", "Oz"])
    parser.add_argument("--latency", action="append", type=float)
    parser.add_argument("--contrast", dest="contrasts", action="append", type=int, choices=config.CONTRASTS)
    parser.add_argument("--transition", choices=TRANSITION_TITLES, default=transition_mode(settings.EPOCH_TRANSITION))
    parser.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    args = parser.parse_args()
    args.channel = list(dict.fromkeys(args.channel or ["O1", "O2", "Oz"]))
    args.latency = list(dict.fromkeys(args.latency or [50., 100., 145.]))
    args.contrasts = list(dict.fromkeys(args.contrasts or [12, 15]))
    args.half_width_deg = 45.0
    args.min_epochs = settings.MIN_EPOCHS
    args.pool_directions = True
    args.recording = list(dict.fromkeys(args.recording))
    if any(recording not in config.DATA_FOLDERS_DICT[args.center] for recording in args.recording):
        parser.error("A requested recording does not belong to the selected center.")
    if any(not np.isfinite(latency) or latency < 0 for latency in args.latency):
        parser.error("Phase latencies must be finite and nonnegative.")

    trials, subject_rows, records = [], [], []
    waves_by_latency = {latency: {(channel, contrast): [] for channel, contrast in product(args.channel, args.contrasts)}
                        for latency in args.latency}
    for recording in args.recording:
        for epochs, rows, waves, record in analyze_recording(args, recording):
            trials.append(epochs)
            subject_rows.extend(rows)
            records.append(record)
            for (_, contrast), wave in waves.items():
                waves_by_latency[record["latency_ms"]][record["channel"], contrast].append(wave)
        print(f"Completed {recording}", flush=True)

    folder = args.output_dir / f"center_{args.center}" / args.transition / "channel_phase_car"
    folder.mkdir(parents=True, exist_ok=True)
    people = pd.DataFrame(subject_rows)
    summary = summarize(people.drop(columns="direction").rename(columns={"channel": "direction"}),
                        group_by=("latency_ms", "direction", "nominal_de"))
    for latency in args.latency:
        plot_waveforms(summary[summary.latency_ms == latency], waves_by_latency[latency],
                       args.center, folder, filename=f"phase_waveforms_{latency:g}ms.png",
                       title=f"CAR EEG | {latency:g} ms | center {args.center}")
    summary.rename(columns={"direction": "channel"}).to_csv(folder / "summary.csv", index=False)
    people.to_csv(folder / "subjects.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(folder / "epochs.csv", index=False)
    manifest = dict(center=args.center, reference="CAR", channels=args.channel, latencies_ms=args.latency,
                    contrasts=args.contrasts, transition=args.transition, pool_directions=True,
                    alpha_peak_search_hz=ALPHA_PEAK_SEARCH_HZ, phase_half_bandwidth_hz=PHASE_HALF_BANDWIDTH_HZ,
                    phase_centers_deg=PHASE_CENTERS, half_width_deg=args.half_width_deg,
                    test="paired_wilcoxon_two_sided", holm_family_size=len(summary), records=records)
    (folder / "settings.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Results: {folder}")


if __name__ == "__main__":
    main()
