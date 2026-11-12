"""Согласованность амплитуд VEP между людьми от накопленного времени на пару."""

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
from analysis_scope import configure_experiment, result_directory, transition_mode, transition_title
from data_loading import person_process
from stress_time_analysis.analysis import KEYS, prepare_record
from stress_time_analysis.timing import condition_timing
from interobserver_stress import settings as cfg
from interobserver_stress.analysis import analyze_center
from interobserver_stress.plots import plot_group, plot_individual

PEAKS = {'amp': 'P100', 'neg_amp': 'N145'}


def save_plots(tables, folder, center):
    group, individual = tables['group_summary'], tables['individual_summary']
    title = f"Центр {center} · {PEAKS[cfg.FIELD]} · {transition_title()}"
    fig = plot_group(group, individual, title)
    fig.savefig(folder / 'interobserver_stress_time.png', dpi=cfg.SETTINGS.dpi)
    plt.close(fig)
    for recording, part in individual.groupby('recording', sort=False):
        destination = folder / recording
        destination.mkdir(parents=True, exist_ok=True)
        fig = plot_individual(part, f'Испытуемый от {recording}\n{title}')
        fig.savefig(destination / 'interobserver_stress_time.png', dpi=cfg.SETTINGS.dpi)
        plt.close(fig)


def run(subjects, root, plots_only=False):
    cfg.SETTINGS.validate()
    if cfg.FIELD not in PEAKS:
        raise ValueError('FIELD должен быть amp или neg_amp')
    if not subjects or len(set(map(tuple, subjects))) != len(subjects):
        raise ValueError('Нужен непустой список без повторов испытуемых')
    centers = sorted({c for c, _ in subjects})
    for center in centers:
        if sum(c == center for c, _ in subjects) < 2:
            raise ValueError(f'Центр {center}: нужны минимум два человека для сравнения с остальными')
    for center in centers:
        indices = [i for c, i in subjects if c == center]
        names = [config.DATA_FOLDERS_DICT[center][i] for i in indices]
        folder = result_directory(root, center) / PEAKS[cfg.FIELD]
        if plots_only:
            tables = {name: pd.read_csv(folder / f'{name}.csv') for name in ('group_summary', 'individual_summary')}
            if set(tables['individual_summary'].recording) != set(names):
                raise ValueError(f'Центр {center}: состав группы изменился, нужен запуск без --plots-only')
        else:
            records, timings = [], []
            for index, recording in zip(indices, names):
                print(f'\n=== Межнаблюдательский STRESS: центр {center} / {recording} ===', flush=True)
                path = config.BASE_DATA_DIR / f'center_{center}' / recording / config.FILE_NAMES['timestamps']
                with path.open(encoding='utf-8-sig') as stream:
                    timing = condition_timing(json.load(stream), KEYS, transition_mode())
                epochs = person_process(center, recording)
                record = prepare_record(epochs, center, index, recording, {}, timing)
                del epochs
                records.append(record)
                timings.extend(dict(recording=recording, direction=k[0], nominal_dE=k[1], **v) for k, v in timing.items())
                destination = folder / recording
                destination.mkdir(parents=True, exist_ok=True)
                record.pop('component_scores').to_csv(destination / 'component_selection.csv', index=False)
            tables = analyze_center(records, cfg.SETTINGS, cfg.FIELD, normalization=config.AMP_NORM)
            tables['timing'] = pd.DataFrame(timings)
            for name, table in tables.items():
                table.to_csv(folder / f'{name}.csv', index=False)
            metadata = dict(method='leave_one_out_signed_amplitude_stress_v1', field=cfg.FIELD,
                            center=center, recordings=names, normalization=config.AMP_NORM,
                            transition_mode=transition_mode(), n_values=cfg.SETTINGS.n_values,
                            repeats=cfg.SETTINGS.repeats, seed=cfg.SETTINGS.seed,
                            reference='mean_of_other_participants_at_same_n', group_statistic='mean_stress_across_all_people',
                            timing='N_times_mean_reference_plus_test_duration_per_epoch_excluding_response_pauses',
                            full_recording_calibration=True, epoch_policy='cap_at_available_v1')
            (folder / 'settings.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        save_plots(tables, folder, center)
        print(f'Результаты: {folder}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=cfg.RESULTS_DIR)
    parser.add_argument('--plots-only', action='store_true', help='Перерисовать сохранённые таблицы без BDF')
    args = parser.parse_args()
    subjects = configure_experiment(cfg.SUBJECTS, cfg.EPOCH_TRANSITION)
    run(subjects, args.output_dir, args.plots_only)


if __name__ == '__main__':
    main()
