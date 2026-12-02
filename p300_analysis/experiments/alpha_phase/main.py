"""Зависимость амплитуды P1 от фазы затылочного альфа-ритма."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from analysis_scope import TRANSITION_TITLES, transition_mode
from component_selection import select_component
from data_loading import person_process
from peaks import extract_local_peak
from xdawn import fit_xdawn

from experiments.alpha_phase import settings
from experiments.alpha_phase.alpha import (
    ALPHA_BAND_HZ, ALPHA_PEAK_SEARCH_HZ, PHASE_HALF_BANDWIDTH_HZ,
    SSD_FLANKS_HZ, SSD_DIRECTORY, SSD_N_CANDIDATES,
    find_bad_intervals, inspect_ssd, phase_at_events, read_alpha_phase, read_eeg,
)
from experiments.alpha_phase.analysis import PHASE_CENTERS, label_phases, subject_contrasts, summarize


def bdf_path(center, recording):
    return config.BASE_DATA_DIR / f"center_{center}" / recording / config.FILE_NAMES["EEG"]


def annotate_bad_intervals(raw, intervals):
    if intervals:
        onset, end = np.asarray(intervals).T
        raw.annotations.append(raw.first_time + onset, end - onset, "BAD_alpha_artifact")


def saved_bad_intervals(model):
    path = model.with_name("bad_intervals.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def analyze_subject(args, recording, index, model):
    raw = read_eeg(bdf_path(args.center, recording))
    intervals = find_bad_intervals(raw)
    if intervals != saved_bad_intervals(model):
        raise ValueError(f"{recording}: bad intervals changed; rerun inspect and select SSD again.")
    annotate_bad_intervals(raw, intervals)
    analytic, first_samp, sfreq, sign_alpha, peak_hz, phase_band = read_alpha_phase(raw, model, index)
    del raw
    epochs, times, projected, amplitude, parameters = prepare_p100(args, recording, intervals)
    if not np.isclose(sfreq, epochs.info["sfreq"], rtol=0, atol=1e-9):
        raise ValueError("Phase and epoch sampling frequencies differ.")
    phases, envelope, delay = phase_at_events(
        analytic, epochs.events[:, 0], first_samp, sfreq, args.phase_latency_ms,
    )
    trials, rows, waves, scale = compare_phases(args, epochs, times, projected, amplitude, phases, envelope)
    record_settings = dict(recording=recording, ssd_index=index, ssd_sign=sign_alpha,
                           alpha_peak_hz=peak_hz, phase_band_hz=phase_band,
                           bad_intervals_seconds=intervals, p1_scale=scale,
                           actual_phase_latency_ms=1000 * delay / sfreq, **parameters)
    return trials.rename(columns={"alpha_envelope": "alpha_envelope_ssd"}).assign(
        center=args.center, recording=recording,
    ), rows, waves, record_settings


def prepare_p100(args, recording, intervals, car=False):
    def preprocess(raw):
        annotate_bad_intervals(raw, intervals)
        if car:
            raw.set_eeg_reference("average", projection=False)

    epochs = person_process(args.center, recording, include_event_details=True,
                            transition=args.transition, raw_preprocess=preprocess)
    epochs.pick("eeg", exclude="bads")
    person_idx = config.DATA_FOLDERS_DICT[args.center].index(recording)
    key = args.center, person_idx
    # CAR removes the common spatial dimension and leaves a singular covariance.
    reg = 1e-6 if car else None
    weights, _ = fit_xdawn(epochs, reg=reg)
    component, scores, erps = select_component(epochs, weights, config.SUBJECT_COMPONENTS.get(key))
    selected = scores.iloc[component - 1]
    times = epochs.times * 1000
    latency = float(selected.p100_time_ms)
    sign = float(selected.sign)
    override = config.SUBJECT_PEAK_WINDOW_OVERRIDES.get(key, {}).get("p100")
    if override is not None:
        _, latency = extract_local_peak(erps[component - 1], times, override, sign, +1, latency)
        if not np.isfinite(latency):
            raise ValueError(f"{recording}: в ручном окне {override} не найден P100.")
    p1_window = (latency - settings.P1_HALF_WIDTH_MS, latency + settings.P1_HALF_WIDTH_MS)
    window_mask = (times >= p1_window[0]) & (times <= p1_window[1])
    projected = np.einsum("c,nct->nt", weights[component - 1],
                          epochs.get_data(copy=False)) * (sign * 1e6)

    parameters = dict(xdawn_component=component, xdawn_reg=reg, p1_latency_ms=latency, p1_window_ms=p1_window)
    return epochs, times, projected, projected[:, window_mask].mean(axis=1), parameters


def compare_phases(args, epochs, times, projected, amplitude, phases, envelope):
    trials = epochs.metadata.rename(columns={"dE": "nominal_de"}).reset_index(drop=True)
    trials = trials.assign(eeg_sample=epochs.events[:, 0], alpha_phase_deg=phases,
                           alpha_envelope=envelope,
                           phase_group=label_phases(phases, args.half_width_deg),
                           p1_xdawn=amplitude)
    trials["eligible_condition"] = (trials["nominal_de"].isin(config.CONTRASTS)
                                    & trials["direction"].isin(config.DIRECTIONS))
    # Как в основном анализе: среднее модулей амплитуд цветовых условий.
    # Масштаб определяется до отбора по фазе и применяется ко всем эпохам.
    eligible = trials[trials["eligible_condition"]]
    scale = float(eligible.groupby(["direction", "nominal_de"])["p1_xdawn"].mean().abs().mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{recording}: не удалось определить положительный масштаб P1.")
    trials["p1_normalized"] = trials["p1_xdawn"] / scale
    rows, waves, used = subject_contrasts(trials[trials["eligible_condition"]], projected / scale,
                                         times, args.contrasts, config.DIRECTIONS, args.min_epochs,
                                         pool_directions=args.pool_directions)
    trials["used_for_comparison"] = trials.index.isin(used)
    trials = trials[trials["eligible_condition"] & trials["nominal_de"].isin(args.contrasts)]
    return trials, rows, waves, scale


def plot_waveforms(summary, waveforms, center, folder, filename="phase_waveforms.png", title=None):
    fig, axes = plt.subplots((len(summary) + 1) // 2, 2, figsize=(10, max(4, ((len(summary) + 1) // 2) * 2.5)),
                             sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes.flat, summary.itertuples()):
        direction_label = "" if row.direction == "all" else f"{row.direction} · "
        data = waveforms[(row.direction, row.nominal_de)]
        if data:
            lo = max(times[0] for times, _, _ in data)
            hi = min(times[-1] for times, _, _ in data)
            times = data[0][0]
            grid = times[(times >= lo) & (times <= hi)]
            for i, color, label in [(1, "#256D85", "0° (пик)"), (2, "#BA4C30", "180° (впадина)")]:
                mean = np.mean([np.interp(grid, wave[0], wave[i]) for wave in data], axis=0)
                ax.plot(grid, mean, color=color, label=label)
        else:
            ax.text(0.5, 0.5, "Нет парных данных", transform=ax.transAxes, ha="center")
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set(xlim=(-100, 300), title=f"{direction_label}ΔE {row.nominal_de:g} · участников {row.n_subjects_paired}")
    for ax in list(axes.flat)[len(summary):]:
        ax.set_visible(False)
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best")
            break
    fig.suptitle(title or f"Затылочная альфа и xDAWN · центр {center}")
    fig.supxlabel("Время от стимула, мс")
    fig.supylabel("Нормированная амплитуда")
    fig.savefig(folder / filename, dpi=150)
    plt.close(fig)


def parse_choices(values, recordings, parser):
    choices = {}
    for value in values:
        recording, sep, index = value.partition("=")
        if not sep or recording not in recordings or not index.isdecimal() or recording in choices:
            parser.error(f"Некорректное или повторное назначение SSD: {value!r}. "
                         "Используйте --ssd-component ЗАПИСЬ=ИНДЕКС.")
        choices[recording] = int(index)
    missing = set(recordings) - choices.keys()
    if missing:
        parser.error(f"Выберите SSD по диагностике для записей: {', '.join(sorted(missing))}")
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--center", type=int, choices=sorted(config.DATA_FOLDERS_DICT), required=True)
    common.add_argument("--recording", action="append", help="Папка записи. Можно повторять.")
    common.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    diagnostics = commands.add_parser("inspect", parents=[common], help="Обучить SSD и сохранить графики")
    diagnostics.add_argument("--properties", type=int, default=SSD_N_CANDIDATES,
                             help="Сколько лучших по рейтингу компонент показать подробно")
    diagnostics.add_argument("--show-sources", action="store_true", help="Открыть просмотр временных рядов")
    run = commands.add_parser("analyze", parents=[common], help="Сравнить P1 в двух фазовых группах")
    run.add_argument("--ssd-component", action="append", default=[], metavar="RECORDING=INDEX",
                     help="Индекс SSD с нуля. Указать для каждой записи.")
    run.add_argument("--transition", choices=TRANSITION_TITLES,
                     default=transition_mode(settings.EPOCH_TRANSITION))
    run.add_argument("--phase-latency-ms", type=float, default=settings.PHASE_LATENCY_MS)
    run.add_argument("--half-width-deg", type=float, default=settings.PHASE_HALF_WIDTH_DEG)
    run.add_argument("--pool-directions", action="store_true",
                     help="Pool matched directions into one pair per contrast and participant.")
    run.add_argument("--contrast", dest="contrasts", type=int, action="append",
                     choices=config.CONTRASTS)
    run.add_argument("--min-epochs", type=int, default=settings.MIN_EPOCHS,
                     help="Минимум эпох каждой фазы на направление и переход")
    args = parser.parse_args()

    available = config.DATA_FOLDERS_DICT[args.center]
    recordings = list(dict.fromkeys(args.recording or available))
    if any(recording not in available for recording in recordings):
        parser.error(f"Записи центра {args.center}: {', '.join(available)}")
    center_folder = args.output_dir / f"center_{args.center}"
    ssd_folder = center_folder / SSD_DIRECTORY
    models = {name: ssd_folder / name / "alpha-ssd.npz" for name in recordings}
    if args.command == "inspect":
        if args.properties < 0:
            parser.error("--properties должно быть ≥ 0")
        failures = []
        for name in recordings:
            path = bdf_path(args.center, name)
            try:
                raw = read_eeg(path)
                intervals = find_bad_intervals(raw)
                model = models[name]
                annotate_bad_intervals(raw, intervals)
                force_refit = intervals != saved_bad_intervals(model)
                inspect_ssd(raw, model.parent, args.properties, args.show_sources, force_refit)
                model.with_name("bad_intervals.json").write_text(
                    json.dumps(intervals, indent=2), encoding="utf-8",
                )
                print(f"{name}: BAD intervals (s): {intervals}", flush=True)
            except (OSError, ValueError) as error:
                failures.append(f"{name}: {error}")
        print(f"Диагностика SSD: {ssd_folder}", flush=True)
        if failures:
            parser.error("Не удалось обработать записи:\n" + "\n".join(failures))
        return

    if (not 0 < args.half_width_deg < 90 or args.min_epochs < 1
            or not np.isfinite(args.phase_latency_ms)):
        parser.error("Полуширина должна быть между 0° и 90°, задержка конечной, минимум эпох ≥ 1.")
    args.contrasts = list(dict.fromkeys(args.contrasts or config.CONTRASTS))
    choices = parse_choices(args.ssd_component, recordings, parser)
    paths = [bdf_path(args.center, name) for name in recordings]
    paths += [path.with_name(config.FILE_NAMES["timestamps"]) for path in paths]
    paths += list(models.values())
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Отсутствуют входные файлы:\n" + "\n".join(missing))

    all_trials, subject_rows, all_settings = [], [], []
    directions = ["all"] if args.pool_directions else config.DIRECTIONS
    all_waves = {(direction, contrast): [] for direction in directions
                 for contrast in args.contrasts}
    for name in recordings:
        trials, rows, waves, record_settings = analyze_subject(args, name, choices[name], models[name])
        all_trials.append(trials)
        subject_rows.extend(dict(center=args.center, recording=name, **row) for row in rows)
        for contrast, wave in waves.items():
            all_waves[contrast].append(wave)
        all_settings.append(record_settings)

    folder = center_folder / args.transition
    if args.pool_directions:
        folder = folder / "pooled_directions"
    folder.mkdir(parents=True, exist_ok=True)
    people = pd.DataFrame(subject_rows)
    summary = summarize(people).assign(center=args.center, transition_mode=args.transition)
    pd.concat(all_trials, ignore_index=True).to_csv(folder / "epochs.csv", index=False)
    people.to_csv(folder / "subjects.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)
    manifest = dict(center=args.center, transition=args.transition,
                    ssd_signal_band_hz=ALPHA_BAND_HZ, ssd_flanking_bands_hz=SSD_FLANKS_HZ,
                    phase_latency_ms=args.phase_latency_ms, alpha_peak_search_hz=ALPHA_PEAK_SEARCH_HZ,
                    phase_half_bandwidth_hz=PHASE_HALF_BANDWIDTH_HZ,
                    half_width_deg=args.half_width_deg, phase_centers_deg=PHASE_CENTERS,
                    contrasts=args.contrasts, pool_directions=args.pool_directions, test="paired_wilcoxon_two_sided",
                    min_epochs=args.min_epochs,
                    records=all_settings)
    (folder / "settings.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    plot_waveforms(summary, all_waves, args.center, folder)
    print(f"Результаты: {folder}")


if __name__ == "__main__":
    main()
