"""Одинаковая группа и средние условия при изменении числа эпох."""

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS, SUBJECT_COMPONENTS, AMP_NORM
from component_selection import select_component
from xdawn import fit_xdawn
from group_analysis import normalize_amplitudes
from epoch_count_analysis.correlations import prepare_peak_windows, extract_peak_samples
from epoch_count_analysis.sampling import requested_grid, sample_averages, condition_rng
from stress_analysis.metrics import stress_statistics

KEYS = [(d, c) for d in DIRECTIONS for c in CONTRASTS]


def prepare_record(epochs, center, person_index, recording, contrasts, timing):
    with mne.use_log_level("WARNING"):
        weights, _ = fit_xdawn(epochs)
    component, scores, _ = select_component(epochs, weights, SUBJECT_COMPONENTS.get((center, person_index)))
    projected = np.einsum("c,nct->nt", weights[component - 1], epochs.get_data()) * 1e6
    times = epochs.times * 1000
    windows = prepare_peak_windows(projected.mean(axis=0), times, (center, person_index))
    metadata = epochs.metadata.reset_index(drop=True)
    signals = {}
    for key in KEYS:
        indices = np.flatnonzero((metadata.direction == key[0]) & (metadata.dE == key[1]))
        if not len(indices):
            raise ValueError(f"{recording}: нет эпох для {key}; состав условий нельзя сократить")
        signals[key] = projected[indices]
    return dict(center=center, recording=recording, component=component, component_scores=scores,
                times=times, peak_windows=windows, signals=signals, contrasts=contrasts, timing=timing,
                available_epochs={key: len(signals[key]) for key in KEYS}, peak_samples={})


def make_scopes(records, settings):
    centers = sorted({r['center'] for r in records})
    scopes = [('all', centers, KEYS)]
    for center in centers:
        scopes.append((f'center {center}', [center], KEYS))
        scopes.extend((f'center {center} {d}', [center], [k for k in KEYS if k[0] == d]) for d in DIRECTIONS)
    return [(name, cs, keys, requested_grid([r['available_epochs'][k] for r in records
                                            if r['center'] in cs for k in keys], settings))
            for name, cs, keys in scopes]


def analyze(records, settings, field, columns, normalization=AMP_NORM):
    settings.validate()
    if field not in ('amp', 'neg_amp'):
        raise ValueError('FIELD должен быть amp или neg_amp')
    if len(records) < 2 or len({(r['center'], r['recording']) for r in records}) != len(records):
        raise ValueError('Нужны минимум два разных испытуемых')
    for record in records:
        for key in KEYS:
            if record['available_epochs'].get(key, 0) <= 0:
                raise ValueError(f"{record['recording']}: нет эпох для {key}")
            if not np.isfinite(record['timing'][key]['seconds_per_epoch']) or record['timing'][key]['seconds_per_epoch'] <= 0:
                raise ValueError(f"{record['recording']}: некорректное время для {key}")
            for column in columns:
                if not np.isfinite(record['contrasts'][column][key]) or record['contrasts'][column][key] < 0:
                    raise ValueError(f"{record['recording']}: некорректный ΔE для {key}")
    scopes = make_scopes(records, settings)
    ns = sorted({n for _, _, _, grid in scopes for n in grid})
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
        print(f"  Пики готовы: центр {record['center']} / {record['recording']}", flush=True)

    centers = sorted({r['center'] for r in records})
    point_keys = [(center, key) for center in centers for key in KEYS]
    scope_indices = {name: [i for i, (c, k) in enumerate(point_keys) if c in cs and k in keys]
                     for name, cs, keys, _ in scopes}
    samples, usage = [], []
    for n in ns:
        print(f"  STRESS: N={n}, повторов {settings.repeats}", flush=True)
        for record in records:
            for key in KEYS:
                used = min(n, record['available_epochs'][key])
                usage.append(dict(center=record['center'], recording=record['recording'], direction=key[0],
                                  nominal_dE=key[1], n=n, used_epochs=used,
                                  available_epochs=record['available_epochs'][key],
                                  time_budget_s=n * record['timing'][key]['seconds_per_epoch'],
                                  used_equivalent_time_s=used * record['timing'][key]['seconds_per_epoch']))
        for repeat in range(settings.repeats):
            people = []
            for record in records:
                people.append(dict(label=record['recording'], **{
                    f: {key: record['peak_samples'][key][min(n, record['available_epochs'][key])][f][repeat]
                        for key in KEYS} for f in ('amp', 'neg_amp')}))
            normalize_amplitudes(people, normalization, verbose=False)
            means, xs = [], {column: [] for column in columns}
            for center, key in point_keys:
                valid = [i for i, r in enumerate(records) if r['center'] == center and np.isfinite(people[i][field][key])]
                means.append(np.mean([people[i][field][key] for i in valid]) * (-1 if field == 'neg_amp' else 1)
                             if valid else np.nan)
                for column in columns:
                    xs[column].append(np.mean([records[i]['contrasts'][column][key] for i in valid]) if valid else np.nan)
            means = np.asarray(means)
            for name, cs, keys, grid in scopes:
                if n not in grid:
                    continue
                indices = scope_indices[name]
                # Сначала среднее по людям в условии, затем по условиям, как для STRESS.
                seconds = np.mean([np.mean([r['timing'][k]['seconds_per_epoch'] for r in records if r['center'] == c])
                                   for c, k in (point_keys[i] for i in indices)])
                for column in columns:
                    metric = stress_statistics(np.asarray(xs[column])[indices], means[indices])
                    samples.append(dict(scope=name, n=n, time_per_pair_s=n * seconds, repeat=repeat,
                                        dE_column=column, n_subjects=sum(r['center'] in cs for r in records),
                                        **metric))
    samples = pd.DataFrame(samples)
    rows = []
    for (scope, column, n), part in samples.groupby(['scope', 'dE_column', 'n'], sort=False):
        finite = part.stress[np.isfinite(part.stress)]
        q = np.quantile(finite, [.05, .5, .95]) if len(finite) else [np.nan] * 3
        rows.append(dict(scope=scope, dE_column=column, n=n, time_per_pair_s=part.time_per_pair_s.iloc[0],
                         n_subjects=int(part.n_subjects.iloc[0]), repeats=len(part), valid_repeats=len(finite),
                         stress_q05=q[0], stress_median=q[1], stress_q95=q[2],
                         point_count_min=int(part.n_points.min()), point_count_max=int(part.n_points.max()),
                         negative_scale_repeats=int((part.stress_status == 'negative_scale').sum())))
    return pd.DataFrame(rows), samples, pd.DataFrame(usage)
