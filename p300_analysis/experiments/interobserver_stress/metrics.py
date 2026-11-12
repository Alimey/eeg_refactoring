"""STRESS для двух знаковых векторов амплитуд, без свободного сдвига."""

import numpy as np
import pandas as pd


def amplitude_stress(person, reference):
    x, y = np.asarray(person, float), np.asarray(reference, float)
    if x.ndim != 1 or x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Нужны два конечных одномерных вектора одинаковой длины')
    result = dict(stress=np.nan, stress_scale=np.nan, stress_status='ok', n_points=len(x),
                  n_negative_person=int((x < 0).sum()), n_negative_reference=int((y < 0).sum()))
    if len(x) < 3:
        return dict(result, stress_status='too_few_pairs')
    xscale, yscale = np.max(np.abs(x)), np.max(np.abs(y))
    if xscale == 0 or yscale == 0:
        return dict(result, stress_status='zero_vector')
    a, b = x / xscale, y / yscale
    dot = float(a @ b)
    if dot == 0:
        return dict(result, stress=100., stress_status='orthogonal_vectors')
    factor = float((a @ a) / dot)
    value = 100 * np.linalg.norm(b - (dot / float(a @ a)) * a) / np.linalg.norm(b)
    return dict(result, stress=float(np.clip(value, 0, 100)), stress_scale=factor * (xscale / yscale),
                stress_status='negative_scale' if dot < 0 else 'ok')


def normalize_responses(values, mode):
    values = np.asarray(values, float).copy()
    if mode is None:
        return values
    if mode not in ('subject', 'group'):
        raise ValueError(f'Неизвестная нормировка: {mode}')
    finite = np.isfinite(values)
    if mode == 'subject':
        counts = finite.sum(axis=1, keepdims=True)
        sums = np.where(finite, np.abs(values), 0).sum(axis=1, keepdims=True)
    else:
        counts, sums = finite.sum(), np.where(finite, np.abs(values), 0).sum()
    scales = sums / np.maximum(counts, 1)
    # Нулевой вектор остаётся нулевым и получает явный zero_vector в STRESS.
    return values / np.where(scales > 0, scales, 1.)


def leave_one_out(values):
    values = np.asarray(values, float)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError('Нужны минимум два человека и матрица человек × условие')
    # Один набор условий для всех сравнений в данном случайном повторе.
    values = values[:, np.isfinite(values).all(axis=0)]
    rows = []
    for i, person in enumerate(values):
        reference = np.mean(np.delete(values, i, axis=0), axis=0)
        rows.append(dict(person_index=i, n_reference_subjects=len(values) - 1,
                         **amplitude_stress(person, reference)))
    return pd.DataFrame(rows)
