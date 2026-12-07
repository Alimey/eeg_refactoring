"""STRESS для двух знаковых векторов амплитуд, без свободного сдвига."""

import numpy as np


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


def normalize_response(values, scale_values=None):
    """Общий положительный масштаб для одного профиля или двух половин."""
    basis = values if scale_values is None else scale_values
    finite = basis[np.isfinite(basis)]
    scale = np.mean(np.abs(finite)) if finite.size else 0.0
    # Нулевой вектор получает явный статус zero_vector при сравнении.
    return values / scale if scale > 0 else values
