"""Средние VEP и пики P100/N145 отдельно для двух типов переходов."""

import numpy as np

from analysis_scope import selected_transitions
from component_selection import select_component
from config import DIRECTIONS, NEG_TEMPLATE_END, P100_TEMPLATE_WINDOW, SUBJECT_COMPONENTS
from peaks import detect_subject_peak_pair
from xdawn import fit_xdawn
from transition_comparison.settings import TRANSITIONS, XDAWN_TRAINING

VIEWS = ("all",) + tuple(DIRECTIONS)


def find_peaks(wave, times, sign=1.0):
    """P100 и N145 кривой с заданным знаком; NaN, если пара не найдена."""
    try:
        _, p_time, n_time = detect_subject_peak_pair(wave, times, signs=(sign,))
    except RuntimeError:
        return dict(p100_ms=np.nan, p100_uv=np.nan, n145_ms=np.nan, n145_uv=np.nan)
    p_i, n_i = (int(np.argmin(np.abs(times - value))) for value in (p_time, n_time))
    return dict(p100_ms=p_time, p100_uv=float(wave[p_i]), n145_ms=n_time, n145_uv=float(wave[n_i]))


def response_scale(wave, times):
    """Размах ответа в окне P100–N145, мкВ."""
    window = (times >= P100_TEMPLATE_WINDOW[0]) & (times <= NEG_TEMPLATE_END)
    return float(np.ptp(wave[window]))


def subject_waves(epochs, key=None, training=XDAWN_TRAINING):
    """
    Средние кривые выбранной компоненты xDAWN по переходам и направлениям.

    Фильтр и знак общие для обоих переходов; пики ищутся у каждой кривой отдельно.
    """
    metadata = epochs.metadata.reset_index(drop=True)
    train = metadata.transition.isin(selected_transitions(training)).to_numpy()
    if not train.any():
        raise ValueError(f"Нет эпох для обучения xDAWN в режиме {training}")
    train_epochs = epochs[np.flatnonzero(train)]
    weights, patterns = fit_xdawn(train_epochs)
    component, scores, _ = select_component(train_epochs, weights, SUBJECT_COMPONENTS.get(key))
    times = epochs.times * 1000
    projected = np.einsum("c,nct->nt", weights[component - 1], epochs.get_data(copy=False)) * 1e6
    sign, _, _ = detect_subject_peak_pair(projected[train].mean(axis=0), times)
    projected *= sign
    combined = projected[train].mean(axis=0)
    waves, counts, peaks = {}, {}, {}
    for transition in TRANSITIONS:
        for view in VIEWS:
            keep = (metadata.transition == transition).to_numpy().copy()
            if view != "all":
                keep &= (metadata.direction == view).to_numpy()
            counts[transition, view] = int(keep.sum())
            if not keep.any():
                continue
            wave = projected[keep].mean(axis=0)
            waves[transition, view] = wave
            peaks[transition, view] = find_peaks(wave, times)
    return dict(times=times, component=component, sign=sign, scale=response_scale(combined, times),
                waves=waves, counts=counts, peaks=peaks, component_scores=scores,
                pattern=patterns[component - 1] * sign)


def group_waves(subjects, normalize=True):
    """Среднее и SEM по людям для каждого перехода и направления; пики на среднем."""
    times = subjects[0]["times"]
    waves, sem, counts, peaks = {}, {}, {}, {}
    for transition in TRANSITIONS:
        for view in VIEWS:
            curves = [s["waves"][transition, view] / (s["scale"] if normalize else 1.0)
                      for s in subjects if (transition, view) in s["waves"]]
            counts[transition, view] = len(curves)
            if not curves:
                continue
            stack = np.vstack(curves)
            waves[transition, view] = stack.mean(axis=0)
            sem[transition, view] = (stack.std(axis=0, ddof=1) / np.sqrt(len(curves))
                                     if len(curves) > 1 else np.zeros_like(times))
            peaks[transition, view] = find_peaks(waves[transition, view], times)
    return dict(times=times, waves=waves, sem=sem, counts=counts, peaks=peaks)


def peak_table(label, entry, unit):
    rows = []
    for (transition, view), values in entry["peaks"].items():
        rows.append(dict(recording=label, transition=transition, view=view,
                         n=entry["counts"][transition, view], unit=unit, **values))
    return rows
