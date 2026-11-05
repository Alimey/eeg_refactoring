"""Индивидуальные показатели VEP, групповой сбор и нормировка."""

import numpy as np
from data_loading import person_process
from contrasts import load_subject_contrasts
from xdawn import fit_xdawn
from component_selection import select_component
from analysis_scope import transition_mode
from peaks import detect_subject_peak_pair, make_adaptive_peak_windows, extract_local_peak
from config import (CONTRAST_AXES, CONTRAST_COLUMN, CONTRASTS, DATA_FOLDERS_DICT, DIRECTIONS, SUBJECTS,
                    SUBJECT_COMPONENTS, SUBJECT_PEAK_WINDOW_OVERRIDES)


def analyze_subject(center, folder, person_idx=None, epochs=None, contrast_by_cell=None):
    """Общий расчёт одного человека для предварительного и группового анализа."""
    if person_idx is None and folder in DATA_FOLDERS_DICT.get(center, []):
        person_idx = DATA_FOLDERS_DICT[center].index(folder)
    key = center, person_idx
    if contrast_by_cell is None:
        contrast_by_cell = load_subject_contrasts(center, folder)
    contrast_axes = {
        key: contrast_by_cell if axis["column"] == CONTRAST_COLUMN
        else load_subject_contrasts(center, folder, column=axis["column"])
        for key, axis in CONTRAST_AXES.items()
    }
    if epochs is None:
        epochs = person_process(center, folder)
    weights, patterns = fit_xdawn(epochs)
    component, scores, candidate_erps = select_component(epochs, weights, SUBJECT_COMPONENTS.get(key))
    comp_idx = component - 1
    times = epochs.times * 1000
    projected = np.einsum('c,nct->nt', weights[comp_idx], epochs.get_data(copy=False)) * 1e6
    erp = projected.mean(axis=0)
    sign, p_time, n_time = detect_subject_peak_pair(erp, times)
    p_window, n_window = make_adaptive_peak_windows(p_time, n_time)
    override = SUBJECT_PEAK_WINDOW_OVERRIDES.get(key, {})
    p_window = tuple(override.get('p100', p_window))
    n_window = tuple(override.get('neg', n_window))
    print(f"  {folder}: xDAWN {component}, режим {scores.iloc[comp_idx].selection_mode}, "
          f"оценка {scores.iloc[comp_idx].score:.3g}", flush=True)
    amplitudes, negative, counts = {}, {}, {}
    metadata = epochs.metadata.reset_index(drop=True)
    for direction in DIRECTIONS:
        for contrast in CONTRASTS:
            cell = direction, contrast
            keep = ((metadata.direction == direction) & (metadata.dE == contrast)).to_numpy()
            counts[cell] = int(keep.sum())
            if not keep.any():
                amplitudes[cell] = negative[cell] = np.nan
                continue
            mean = projected[keep].mean(axis=0)
            amplitudes[cell], _ = extract_local_peak(mean, times, p_window, sign, +1, p_time)
            negative[cell], _ = extract_local_peak(mean, times, n_window, sign, -1, n_time)
    result = dict(label=folder, center=center, component=component, contrast=contrast_by_cell,
                  contrast_axes=contrast_axes,
                  transition_mode=transition_mode(),
                  amp=amplitudes, neg_amp=negative, epoch_counts=counts)
    diagnostics = dict(label=folder, center=center, times=times, erp=erp * sign,
                       transition_mode=transition_mode(),
                       p100_template=p_time, neg_template=n_time,
                       p100_window=p_window, neg_window=n_window,
                       component=component, component_scores=scores,
                       candidate_erps=candidate_erps, patterns=patterns, info=epochs.info.copy())
    topography = (f"{folder} (comp {component})", patterns[comp_idx] * sign, epochs.info.copy())
    return result, diagnostics, topography


def collect_subject_results():
    results, diagnostics, topographies = [], [], []
    for center, index in SUBJECTS:
        folder = DATA_FOLDERS_DICT[center][index]
        print(f"\n=== center {center} / {folder} ===", flush=True)
        result, diagnostic, topography = analyze_subject(center, folder, index)
        results.append(result)
        diagnostics.append(diagnostic)
        topographies.append(topography)
    return results, diagnostics, topographies


def normalize_amplitudes(subject_results, mode, verbose=True):
    """Раздельные положительные масштабы амплитуд P100 и N145."""
    if mode is None:
        return
    if mode not in ("group", "subject"):
        raise ValueError(f"Неизвестный режим нормировки: {mode}")
    groups = [subject_results] if mode == "group" else [[rec] for rec in subject_results]
    for group in groups:
        values = {
            field: [abs(v) for rec in group for v in rec[field].values() if np.isfinite(v)]
            for field in ("amp", "neg_amp")
        }
        if not all(values.values()):
            continue
        scales = {field: float(np.mean(v)) for field, v in values.items()}
        if any(scale == 0 for scale in scales.values()):
            raise ValueError("Нельзя нормировать амплитуды с нулевым масштабом")
        label = "group" if mode == "group" else group[0]["label"]
        if verbose:
            print(f"Нормировка {label}: P100 = {scales['amp']:.4f}, NEG = {scales['neg_amp']:.4f}")
        for rec in group:
            for field, scale in scales.items():
                rec[field] = {key: value / scale for key, value in rec[field].items()}


def subject_value(rec, field, d, c):
    """
    Возвращает показатель человека для направления и контраста.

    При d=None усредняет направления внутри человека.
    """
    if d is not None:
        return rec[field].get((d, c), np.nan)

    values = [
        rec[field][(dd, c)] for dd in DIRECTIONS
        if not np.isnan(rec[field].get((dd, c), np.nan))
    ]
    return float(np.mean(values)) if values else np.nan


def with_contrast_axis(subject_results, key):
    """Копии результатов, у которых ось X ("contrast") заменена мерой CONTRAST_AXES[key]."""
    return [dict(rec, contrast=rec["contrast_axes"][key]) for rec in subject_results]


def subject_contrast(rec, field, d, c):
    """dE (или мера текущей оси X) для тех же условий, что и показатель человека."""
    if d is not None:
        return rec["contrast"][(d, c)]
    values = [
        rec["contrast"][(dd, c)] for dd in DIRECTIONS
        if not np.isnan(rec[field].get((dd, c), np.nan))
    ]
    return float(np.mean(values)) if values else np.nan
