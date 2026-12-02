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
    ICA_BAND_HZ, ICA_DIRECTORY, ICA_N_CANDIDATES, ICA_N_COMPONENTS,
    inspect_ica, phase_at_events, read_alpha_phase, read_eeg,
)
from experiments.alpha_phase.analysis import label_phases, subject_contrasts, summarize


def bdf_path(center, recording):
    return config.BASE_DATA_DIR / f"center_{center}" / recording / config.FILE_NAMES["EEG"]


def analyze_subject(args, recording, index, model):
    analytic, first_samp, sfreq, sign_alpha = read_alpha_phase(
        read_eeg(bdf_path(args.center, recording)), model, index,
    )
    epochs = person_process(args.center, recording, include_event_details=True,
                            transition=args.transition)
    epochs.pick("eeg", exclude="bads")
    if not np.isclose(sfreq, epochs.info["sfreq"], rtol=0, atol=1e-9):
        raise ValueError("Частота дискретизации ЭЭГ и эпох различается.")
    phases, envelope, delay = phase_at_events(
        analytic, epochs.events[:, 0], first_samp, sfreq, args.phase_latency_ms,
    )
    del analytic

    person_idx = config.DATA_FOLDERS_DICT[args.center].index(recording)
    key = args.center, person_idx
    weights, _ = fit_xdawn(epochs)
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

    trials = epochs.metadata.rename(columns={"dE": "nominal_de"}).reset_index(drop=True)
    trials = trials.assign(eeg_sample=epochs.events[:, 0], alpha_phase_deg=phases,
                           alpha_envelope_ica=envelope,
                           phase_group=label_phases(phases, args.half_width_deg),
                           p1_xdawn=projected[:, window_mask].mean(axis=1))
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
                                         times, config.CONTRASTS, args.min_epochs)
    trials["used_for_comparison"] = trials.index.isin(used)
    record_settings = dict(recording=recording, ica_index=index, ica_sign=sign_alpha,
                           xdawn_component=component, p1_latency_ms=latency, p1_window_ms=p1_window,
                           p1_scale=scale, actual_phase_latency_ms=1000 * delay / sfreq)
    return trials.assign(center=args.center, recording=recording), rows, waves, record_settings


def plot_waveforms(summary, waveforms, center, folder):
    fig, axes = plt.subplots((len(summary) + 1) // 2, 2, figsize=(10, 8),
                             sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes.flat, summary.itertuples()):
        data = waveforms[row.nominal_de]
        if data:
            lo = max(times[0] for times, _, _ in data)
            hi = min(times[-1] for times, _, _ in data)
            times = data[0][0]
            grid = times[(times >= lo) & (times <= hi)]
            for i, color, label in [(1, "#256D85", "90° (пик)"), (2, "#BA4C30", "270° (впадина)")]:
                mean = np.mean([np.interp(grid, wave[0], wave[i]) for wave in data], axis=0)
                ax.plot(grid, mean, color=color, label=label)
        else:
            ax.text(0.5, 0.5, "Нет парных данных", transform=ax.transAxes, ha="center")
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set(xlim=(-100, 300), title=f"ΔE {row.nominal_de:g} · участников {row.n_subjects_paired}")
    for ax in list(axes.flat)[len(summary):]:
        ax.set_visible(False)
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best")
            break
    fig.suptitle(f"Затылочная альфа и xDAWN · центр {center}")
    fig.supxlabel("Время от стимула, мс")
    fig.supylabel("Нормированная амплитуда")
    fig.savefig(folder / "phase_waveforms.png", dpi=150)
    plt.close(fig)


def parse_choices(values, recordings, parser):
    choices = {}
    for value in values:
        recording, sep, index = value.partition("=")
        if not sep or recording not in recordings or not index.isdecimal() or recording in choices:
            parser.error(f"Некорректное или повторное назначение ICA: {value!r}. "
                         "Используйте --ica-component ЗАПИСЬ=ИНДЕКС.")
        choices[recording] = int(index)
    missing = set(recordings) - choices.keys()
    if missing:
        parser.error(f"Выберите ICA по диагностике для записей: {', '.join(sorted(missing))}")
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--center", type=int, choices=sorted(config.DATA_FOLDERS_DICT), required=True)
    common.add_argument("--recording", action="append", help="Папка записи. Можно повторять.")
    common.add_argument("--output-dir", type=Path, default=settings.RESULTS_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    diagnostics = commands.add_parser("inspect", parents=[common], help="Обучить ICA и сохранить графики")
    diagnostics.add_argument("--properties", type=int, default=ICA_N_CANDIDATES,
                             help="Сколько лучших по рейтингу компонент показать подробно")
    diagnostics.add_argument("--show-sources", action="store_true", help="Открыть просмотр временных рядов")
    run = commands.add_parser("analyze", parents=[common], help="Сравнить P1 в двух фазовых группах")
    run.add_argument("--ica-component", action="append", default=[], metavar="RECORDING=INDEX",
                     help="Индекс ICA с нуля. Указать для каждой записи.")
    run.add_argument("--transition", choices=TRANSITION_TITLES,
                     default=transition_mode(settings.EPOCH_TRANSITION))
    run.add_argument("--phase-latency-ms", type=float, default=settings.PHASE_LATENCY_MS)
    run.add_argument("--half-width-deg", type=float, default=settings.PHASE_HALF_WIDTH_DEG)
    run.add_argument("--min-epochs", type=int, default=settings.MIN_EPOCHS,
                     help="Минимум эпох каждой фазы на направление и переход")
    args = parser.parse_args()

    available = config.DATA_FOLDERS_DICT[args.center]
    recordings = list(dict.fromkeys(args.recording or available))
    if any(recording not in available for recording in recordings):
        parser.error(f"Записи центра {args.center}: {', '.join(available)}")
    center_folder = args.output_dir / f"center_{args.center}"
    ica_folder = center_folder / ICA_DIRECTORY
    models = {name: ica_folder / name / "alpha-ica.fif" for name in recordings}
    if args.command == "inspect":
        if args.properties < 0:
            parser.error("--properties должно быть ≥ 0")
        failures = []
        for name in recordings:
            path = bdf_path(args.center, name)
            try:
                inspect_ica(read_eeg(path), models[name].parent, args.properties, args.show_sources)
            except (OSError, ValueError) as error:
                failures.append(f"{name}: {error}")
        print(f"Диагностика ICA: {ica_folder}", flush=True)
        if failures:
            parser.error("Не удалось обработать записи:\n" + "\n".join(failures))
        return

    if (not 0 < args.half_width_deg < 90 or args.min_epochs < 1
            or not np.isfinite(args.phase_latency_ms)):
        parser.error("Полуширина должна быть между 0° и 90°, задержка конечной, минимум эпох ≥ 1.")
    choices = parse_choices(args.ica_component, recordings, parser)
    paths = [bdf_path(args.center, name) for name in recordings]
    paths += [path.with_name(config.FILE_NAMES["timestamps"]) for path in paths]
    paths += list(models.values())
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Отсутствуют входные файлы:\n" + "\n".join(missing))

    all_trials, subject_rows, all_settings = [], [], []
    all_waves = {contrast: [] for contrast in config.CONTRASTS}
    for name in recordings:
        trials, rows, waves, record_settings = analyze_subject(args, name, choices[name], models[name])
        all_trials.append(trials)
        subject_rows.extend(dict(center=args.center, recording=name, **row) for row in rows)
        for contrast, wave in waves.items():
            all_waves[contrast].append(wave)
        all_settings.append(record_settings)

    folder = center_folder / args.transition
    folder.mkdir(parents=True, exist_ok=True)
    people = pd.DataFrame(subject_rows)
    summary = summarize(people).assign(center=args.center, transition_mode=args.transition)
    pd.concat(all_trials, ignore_index=True).to_csv(folder / "epochs.csv", index=False)
    people.to_csv(folder / "subjects.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)
    manifest = dict(center=args.center, transition=args.transition,
                    ica_training_band_hz=ICA_BAND_HZ, ica_n_components=ICA_N_COMPONENTS,
                    phase_latency_ms=args.phase_latency_ms, phase_band_hz=[8, 12],
                    half_width_deg=args.half_width_deg, min_epochs=args.min_epochs,
                    records=all_settings)
    (folder / "settings.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    plot_waveforms(summary, all_waves, args.center, folder)
    print(f"Результаты: {folder}")


if __name__ == "__main__":
    main()
