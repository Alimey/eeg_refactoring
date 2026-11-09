"""Групповой STRESS от времени предъявления цветовой пары на человека."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import config
from analysis_scope import configure_experiment, transition_mode, transition_title, result_directory
from contrasts import load_subject_contrasts
from data_loading import person_process
from stress_time_analysis import settings as cfg
from stress_time_analysis.analysis import KEYS, prepare_record, analyze
from stress_time_analysis.timing import condition_timing
from stress_time_analysis.plots import plot_curves

PEAKS = {'amp': 'P100', 'neg_amp': 'N145'}


def save_plots(table, root, field, dpi):
    for column, values in table.groupby('dE_column', sort=False):
        groups = [('all_centers', values[values.scope == 'all'], 'вся группа')]
        centers = sorted({int(scope.split()[1]) for scope in values.scope if scope.startswith('center ')})
        groups += [(c, values[values.scope.str.startswith(f'center {c}')], f'центр {c}') for c in centers]
        for center, part, label in groups:
            folder = result_directory(root, center) / PEAKS[field]
            folder.mkdir(parents=True, exist_ok=True)
            fig = plot_curves(part, f'STRESS · {PEAKS[field]} · {label} · {transition_title()}')
            fig.savefig(folder / f'stress_time_{column}.png', dpi=dpi)
            plt.close(fig)


def run(subjects, output_root):
    cfg.SETTINGS.validate()
    if cfg.FIELD not in PEAKS:
        raise ValueError('FIELD должен быть amp или neg_amp')
    records, timings = [], []
    for center, index in subjects:
        recording = config.DATA_FOLDERS_DICT[center][index]
        print(f'\n=== STRESS и время: центр {center} / {recording} ===', flush=True)
        source = config.BASE_DATA_DIR / f'center_{center}' / recording
        with (source / config.FILE_NAMES['timestamps']).open(encoding='utf-8-sig') as stream:
            timing = condition_timing(json.load(stream), KEYS, transition_mode())
        contrasts = {column: load_subject_contrasts(center, recording, column=column) for column in cfg.DE_COLUMNS}
        epochs = person_process(center, recording)
        record = prepare_record(epochs, center, index, recording, contrasts, timing)
        del epochs
        records.append(record)
        timings.extend(dict(center=center, recording=recording, direction=k[0], nominal_dE=k[1], **v)
                       for k, v in timing.items())
        folder = result_directory(output_root, center) / PEAKS[cfg.FIELD] / recording
        folder.mkdir(parents=True, exist_ok=True)
        record.pop('component_scores').to_csv(folder / 'component_selection.csv', index=False)
    summary, samples, usage = analyze(records, cfg.SETTINGS, cfg.FIELD, cfg.DE_COLUMNS)
    timing_table = pd.DataFrame(timings)
    folder = result_directory(output_root, 'all_centers') / PEAKS[cfg.FIELD]
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / 'stress_summary.csv', index=False)
    samples.to_csv(folder / 'stress_repeats.csv', index=False)
    usage.to_csv(folder / 'epoch_usage.csv', index=False)
    timing_table.to_csv(folder / 'timing.csv', index=False)
    metadata = dict(field=cfg.FIELD, transition_mode=transition_mode(), subjects=subjects,
                    normalization=config.AMP_NORM, n_values=cfg.SETTINGS.n_values,
                    repeats=cfg.SETTINGS.repeats, seed=cfg.SETTINGS.seed, de_columns=cfg.DE_COLUMNS,
                    method='signed_stress_condition_means_v1', timing='mean_reference_plus_test_actual_duration',
                    time_axis='requested_n_times_mean_seconds_per_epoch', epoch_policy='cap_at_available_v1',
                    xdawn_and_peak_windows='estimated_from_full_recording')
    (folder / 'settings.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    for center in sorted({r['center'] for r in records}):
        destination = result_directory(output_root, center) / PEAKS[cfg.FIELD]
        summary[summary.scope.str.startswith(f'center {center}')].to_csv(destination / 'stress_summary.csv', index=False)
        usage[usage.center == center].to_csv(destination / 'epoch_usage.csv', index=False)
        timing_table[timing_table.center == center].to_csv(destination / 'timing.csv', index=False)
    save_plots(summary, output_root, cfg.FIELD, cfg.SETTINGS.dpi)
    print(f'Результаты: {output_root}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=cfg.RESULTS_DIR)
    parser.add_argument('--plots-only', action='store_true', help='Перерисовать сохранённую сводку без EEG')
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    if args.plots_only:
        folder = result_directory(args.output_dir, 'all_centers') / PEAKS[cfg.FIELD]
        save_plots(pd.read_csv(folder / 'stress_summary.csv'), args.output_dir, cfg.FIELD, cfg.SETTINGS.dpi)
    else:
        run(subjects, args.output_dir)


if __name__ == '__main__':
    main()
