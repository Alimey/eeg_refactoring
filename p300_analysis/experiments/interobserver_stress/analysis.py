"""Случайные наборы эпох и сравнение с остальными участниками того же центра."""

import numpy as np
import pandas as pd

from config import AMP_NORM
from epoch_count_analysis.sampling import requested_grid, sample_averages, condition_rng
from epoch_count_analysis.correlations import extract_peak_samples
from stress_time_analysis.analysis import KEYS
from interobserver_stress.metrics import normalize_responses, leave_one_out


def summarize(table, keys):
    rows = []
    for identity, part in table.groupby(keys, sort=False):
        finite = part.stress[np.isfinite(part.stress)]
        q = np.quantile(finite, [.05, .5, .95]) if len(finite) else [np.nan] * 3
        row = dict(zip(keys, identity if isinstance(identity, tuple) else (identity,)))
        row.update(time_per_pair_s=part.time_per_pair_s.iloc[0], group_time_per_pair_s=part.group_time_per_pair_s.iloc[0],
                   n_subjects=int(part.n_subjects.iloc[0]), repeats=len(part), valid_repeats=len(finite),
                   stress_q05=q[0], stress_median=q[1], stress_q95=q[2],
                   point_count_min=int(part.n_points.min()), point_count_max=int(part.n_points.max()),
                   negative_scale_repeats=int((part.negative_scales > 0).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_center(records, settings, field, normalization=AMP_NORM):
    settings.validate()
    if field not in ('amp', 'neg_amp'):
        raise ValueError('FIELD должен быть amp или neg_amp')
    if len(records) < 2 or len({r['center'] for r in records}) != 1:
        raise ValueError('Для межнаблюдательского STRESS нужны минимум два человека одного центра')
    if len({r['recording'] for r in records}) != len(records):
        raise ValueError('Одна запись не должна учитываться дважды')
    for record in records:
        for key in KEYS:
            if record['available_epochs'].get(key, 0) <= 0:
                raise ValueError(f"{record['recording']}: нет эпох для {key}")
            seconds = record['timing'][key]['seconds_per_epoch']
            if not np.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"{record['recording']}: некорректное время для {key}")
    ns = requested_grid([r['available_epochs'][k] for r in records for k in KEYS], settings)
    for record in records:
        for key in KEYS:
            wanted = sorted({min(n, record['available_epochs'][key]) for n in ns})
            cache = record['peak_samples'].setdefault(key, {})
            missing = [n for n in wanted if n not in cache]
            if missing:
                rng = condition_rng(record['center'], record['recording'], *key, settings)
                for n, averages in sample_averages(record['signals'][key], missing, settings, rng):
                    cache[n] = extract_peak_samples(averages, record['times'], record['peak_windows'])
        record.pop('signals', None)
        print(f"  Пики готовы: {record['recording']}", flush=True)

    individual_rows, group_rows, usage_rows = [], [], []
    seconds_per_epoch = [np.mean([r['timing'][k]['seconds_per_epoch'] for k in KEYS]) for r in records]
    for n in ns:
        group_time = float(n * np.mean(seconds_per_epoch))
        print(f'  Межнаблюдательский STRESS: N={n}, время на пару ≈ {group_time:.1f} с', flush=True)
        for record in records:
            for key in KEYS:
                used = min(n, record['available_epochs'][key])
                usage_rows.append(dict(center=record['center'], recording=record['recording'], n=n,
                                       direction=key[0], nominal_dE=key[1], used_epochs=used,
                                       available_epochs=record['available_epochs'][key],
                                       time_budget_s=n * record['timing'][key]['seconds_per_epoch'],
                                       used_equivalent_time_s=used * record['timing'][key]['seconds_per_epoch']))
        for repeat in range(settings.repeats):
            values = np.array([[r['peak_samples'][k][min(n, r['available_epochs'][k])][field][repeat]
                                for k in KEYS] for r in records])
            values = normalize_responses(values, normalization) * (-1 if field == 'neg_amp' else 1)
            comparisons = leave_one_out(values)
            common = dict(center=records[0]['center'], n=n, repeat=repeat, n_subjects=len(records),
                          group_time_per_pair_s=group_time)
            for row in comparisons.to_dict('records'):
                i = row.pop('person_index')
                individual_rows.append(dict(**common, recording=records[i]['recording'],
                                            time_per_pair_s=n * seconds_per_epoch[i],
                                            negative_scales=int(row['stress_status'] == 'negative_scale'), **row))
            valid = np.isfinite(comparisons.stress)
            # Не улучшать группу за счёт исключения человека с неопределённым STRESS.
            group_rows.append(dict(**common, time_per_pair_s=group_time,
                                   stress=float(comparisons.stress.mean()) if valid.all() else np.nan,
                                   n_points=int(comparisons.n_points.iloc[0]),
                                   valid_subjects=int(valid.sum()),
                                   negative_scales=int((comparisons.stress_status == 'negative_scale').sum())))
    individual, group = pd.DataFrame(individual_rows), pd.DataFrame(group_rows)
    return dict(individual_repeats=individual, group_repeats=group,
                individual_summary=summarize(individual, ['center', 'recording', 'n']),
                group_summary=summarize(group, ['center', 'n']), epoch_usage=pd.DataFrame(usage_rows))
