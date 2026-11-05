"""Корреляции dE с показателями VEP по тем же точкам, что в основном анализе."""

import numpy as np
import pandas as pd
from analysis_scope import transition_mode
from scipy.stats import rankdata

from config import AMP_NORM, CONTRASTS, DIRECTIONS, SUBJECT_PEAK_WINDOW_OVERRIDES
from group_analysis import normalize_amplitudes, subject_contrast, subject_value
from peaks import detect_subject_peak_pair, extract_local_peak, make_adaptive_peak_windows
from epoch_count_analysis.sampling import EPOCH_POLICY, condition_rng, requested_grid, sample_averages


FIELDS = ('amp', 'neg_amp')
CORRELATION_METHOD = 'main_amplitudes_adjacent_transitions_v4'


def prepare_peak_windows(mean_erp_uv, times, subject_key):
    sign, p100, negative = detect_subject_peak_pair(mean_erp_uv, times)
    p_window, n_window = make_adaptive_peak_windows(p100, negative)
    override = SUBJECT_PEAK_WINDOW_OVERRIDES.get(subject_key, {})
    return (sign, p100, negative, tuple(override.get('p100', p_window)),
            tuple(override.get('neg', n_window)))


def extract_peak_samples(averages_uv, times, windows):
    sign, p100, negative, p_window, n_window = windows
    rows = []
    for average in averages_uv:
        p_amp, _ = extract_local_peak(average, times, p_window, sign, +1, p100)
        n_amp, _ = extract_local_peak(average, times, n_window, sign, -1, negative)
        rows.append((p_amp, n_amp))
    values = np.asarray(rows)
    return {field: values[:, i] for i, field in enumerate(FIELDS)}


def _pearson(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    counts = valid.sum(axis=1)
    x = np.where(valid, x, 0.)
    y = np.where(valid, y, 0.)
    divisor = np.maximum(counts, 1)
    dx = np.where(valid, x - (x.sum(axis=1) / divisor)[:, None], 0.)
    dy = np.where(valid, y - (y.sum(axis=1) / divisor)[:, None], 0.)
    norm = np.sqrt(np.sum(dx ** 2, axis=1) * np.sum(dy ** 2, axis=1))
    varying = ((np.max(np.where(valid, x, -np.inf), axis=1)
                > np.min(np.where(valid, x, np.inf), axis=1))
               & (np.max(np.where(valid, y, -np.inf), axis=1)
                  > np.min(np.where(valid, y, np.inf), axis=1)))
    result = np.full(len(x), np.nan)
    np.divide(np.sum(dx * dy, axis=1), norm, out=result,
              where=(norm > 0) & (counts >= 3) & varying)
    return np.clip(result, -1., 1.), counts


def correlation_coefficients(x, y):
    """Пирсон и Спирмен для строк-повторов; одинаковая маска пропусков и средние ранги."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(valid, x, np.nan), np.where(valid, y, np.nan)
    pearson, counts = _pearson(x, y)
    spearman, _ = _pearson(rankdata(x, axis=1, nan_policy='omit'),
                           rankdata(y, axis=1, nan_policy='omit'))
    return pearson, spearman, counts


def analyze_correlations(records, settings):
    records = sorted(records, key=lambda record: record['recording'])
    if len(records) < 2:
        raise ValueError('Для групповых корреляций нужны минимум два испытуемых')
    if len({record['center'] for record in records}) != 1:
        raise ValueError('Цветовые центры анализируются отдельно')
    if len({record['recording'] for record in records}) != len(records):
        raise ValueError('Один испытуемый не должен учитываться в группе дважды')
    keys = [(direction, nominal) for direction in DIRECTIONS for nominal in CONTRASTS]
    for record in records:
        if record.get('peak_error'):
            raise ValueError(f"{record['recording']}: {record['peak_error']}")
        for key in keys:
            count = record.get('available_epochs', {}).get(key, 0)
            if count <= 0:
                raise ValueError(f"Нет эпох для {record['recording']}, условие {key}")
    panel_ns = {
        direction: requested_grid([record['available_epochs'][key]
                                  for record in records for key in keys
                                  if direction is None or key[0] == direction], settings)
        for direction in [*DIRECTIONS, None]
    }
    ns = sorted({n for values in panel_ns.values() for n in values})
    for record in records:
        for key in keys:
            missing = sorted({min(n, record['available_epochs'][key]) for n in ns}
                             - record.get('peak_samples', {}).get(key, {}).keys())
            if missing:
                if record.get('peak_windows') is None or key not in record.get('signals', {}):
                    raise ValueError(f"Нет результатов для {record['recording']}, {key}: "
                                     "запустите полный анализ заново")
                rng = condition_rng(record['center'], record['recording'], *key, settings)
                for used, average in sample_averages(record['signals'][key], missing, settings, rng):
                    record['peak_samples'][key][used] = extract_peak_samples(
                        average * record['component_scale_uv'], record['times'], record['peak_windows'])

    rows = []
    for n in sorted(ns):
        print(f'  Корреляции: N = {n}, {settings.repeats} повторов, {len(records)} человек', flush=True)
        repeats = []
        for repeat in range(settings.repeats):
            people = []
            for record in records:
                person = {'label': record['recording'], 'contrast': record['contrasts']}
                for field in FIELDS:
                    person[field] = {
                        key: record['peak_samples'][key][min(n, record['available_epochs'][key])][field][repeat]
                        for key in keys
                    }
                people.append(person)
            normalize_amplitudes(people, AMP_NORM, verbose=False)
            repeats.append(people)
        for field in FIELDS:
            for direction in [*DIRECTIONS, None]:
                if n not in panel_ns[direction]:
                    continue
                x, y = [], []
                for people in repeats:
                    x.append([subject_contrast(person, field, direction, nominal)
                              for person in people for nominal in CONTRASTS])
                    y.append([subject_value(person, field, direction, nominal)
                              for person in people for nominal in CONTRASTS])
                pearson, spearman, counts = correlation_coefficients(x, y)
                panel_keys = [key for key in keys if direction is None or key[0] == direction]
                used = [min(n, record['available_epochs'][key])
                        for record in records for key in panel_keys]
                row = {'method': CORRELATION_METHOD, 'center': records[0]['center'],
                       'field': field, 'direction': direction if direction is not None else 'all',
                       'n': n, 'n_subjects': len(records), 'repeats': settings.repeats,
                       'epoch_policy': EPOCH_POLICY, 'used_epochs_min': min(used),
                       'used_epochs_max': max(used), 'total_epochs': sum(used),
                       'capped_cells': sum(value < n for value in used),
                       'recordings': ';'.join(record['recording'] for record in records),
                       'amplitude_normalization': str(AMP_NORM),
                       'point_count_min': int(counts.min()), 'point_count_max': int(counts.max())}
                for name, values in (('pearson', pearson), ('spearman', spearman)):
                    finite = values[np.isfinite(values)]
                    quantiles = np.quantile(finite, [.05, .5, .95]) if len(finite) else [np.nan] * 3
                    row[f'{name}_valid_repeats'] = len(finite)
                    for label, value in zip(('q05', 'median', 'q95'), quantiles):
                        row[f'{name}_{label}'] = float(value)
                rows.append(row)
    return pd.DataFrame(rows).assign(transition_mode=transition_mode())
