"""Потеря силы медианных корреляций относительно результата при 200 эпохах."""

import numpy as np

from epoch_count_analysis.correlations import CORRELATION_METHOD


LOSS_METHOD = 'loss_of_median_correlation_v1'
LOSS_KIND = 'relative_strength_loss'
REFERENCE_N = 200


def correlation_losses(summary, reference_n=REFERENCE_N, kind=LOSS_KIND):
    if summary.empty or 'method' not in summary or set(summary.method) != {CORRELATION_METHOD}:
        raise ValueError('Нужна актуальная correlations.csv: запустите полный анализ')
    if kind not in ('absolute_difference', 'strength_loss', 'relative_strength_loss'):
        raise ValueError(f'Неизвестная мера потерь: {kind}')
    if summary.duplicated(['center', 'field', 'direction', 'n']).any():
        raise ValueError('В таблице повторяются оценки для одного центра, показателя, направления и N')
    summary = summary.reset_index(drop=True)
    result = summary[summary.n <= reference_n].copy()
    result['method'] = LOSS_METHOD
    result['loss_kind'] = kind
    result['reference_n'] = reference_n
    for name in ('pearson', 'spearman'):
        result[f'{name}_reference'] = np.nan
        result[f'{name}_loss'] = np.nan
        result[f'{name}_loss_status'] = 'missing_reference'
    for field in ('used_epochs_min', 'used_epochs_max'):
        result[f'reference_{field}'] = np.nan
    for key, cell in summary.groupby(['center', 'field', 'direction'], sort=False):
        if 'recordings' in cell and len({tuple(sorted(value.split(';'))) for value in cell.recordings}) > 1:
            raise ValueError('Состав группы меняется с N: нельзя сравнить корреляции с эталоном')
        if 'n_subjects' in cell and cell.n_subjects.nunique() > 1:
            raise ValueError('Число людей меняется с N: нельзя сравнить корреляции с эталоном')
        baseline = cell[cell.n == reference_n]
        if baseline.empty:
            continue
        baseline = baseline.iloc[0]
        index = result.index[(result.center == key[0]) & (result.field == key[1])
                             & (result.direction == key[2])]
        for field in ('used_epochs_min', 'used_epochs_max'):
            if field in baseline:
                result.loc[index, f'reference_{field}'] = baseline[field]
        for name in ('pearson', 'spearman'):
            reference = baseline[f'{name}_median']
            current = result.loc[index, f'{name}_median'].to_numpy(dtype=float)
            result.loc[index, f'{name}_reference'] = reference
            if not np.isfinite(reference):
                result.loc[index, f'{name}_loss_status'] = 'undefined_reference'
                continue
            if kind == 'relative_strength_loss' and reference == 0:
                result.loc[index, f'{name}_loss_status'] = 'zero_reference'
                continue
            if kind == 'absolute_difference':
                loss = abs(current - reference)
            else:
                loss = abs(reference) - abs(current)
                if kind == 'relative_strength_loss':
                    loss = 100 * loss / abs(reference)
            loss = np.where(np.isfinite(current), loss, np.nan)
            result.loc[index, f'{name}_loss'] = loss
            result.loc[index, f'{name}_loss_status'] = np.where(np.isfinite(current), 'ok', 'undefined_current')
    return result.reset_index(drop=True)
