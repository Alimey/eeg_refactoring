"""Готовит по одной точке на условие и обучает общую LDA по участникам."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from component_selection import select_component
from config import CONTRASTS, DIRECTIONS
from peaks import extract_local_peak, make_adaptive_peak_windows
from xdawn import fit_xdawn
from direction_lda import settings


EPOCHS_PER_AVERAGE = 10
PEAK_NAMES = ("p100", "n145", "late_positive")
CONDITIONS = tuple(product(DIRECTIONS, CONTRASTS))
AMPLITUDES = [f"{name}_uv" for name in PEAK_NAMES]
LATENCIES = [f"{name}_ms" for name in PEAK_NAMES]
NORMALIZED_AMPLITUDES = [f"{name}_normalized" for name in PEAK_NAMES]
FEATURES = [column for pair in zip(NORMALIZED_AMPLITUDES, LATENCIES) for column in pair]
MISSING_VALUE = 0.0


def fit_peak_projection(train_epochs):
    """Определяет одноканальную проекцию и окна трёх пиков по заданным эпохам."""
    weights, _ = fit_xdawn(train_epochs)
    component, candidates, templates = select_component(train_epochs, weights, allow_missing_pair=True)
    selected = candidates.loc[candidates.selected].iloc[0]
    times = train_epochs.times * 1000
    template = templates[component - 1]
    late_window = settings.LATE_PEAK_WINDOW_MS
    polarities = (1, -1, 1)
    if selected.eligible:
        sign = float(selected.sign)
        early_latencies = (float(selected.p100_time_ms), float(selected.n145_time_ms))
        early_windows = make_adaptive_peak_windows(*early_latencies)
        windows = (*early_windows, late_window)
    else:
        windows = (*settings.EARLY_FALLBACK_WINDOWS_MS, late_window)
        # Знак xDAWN произволен. Без пары P100–N145 используем направление,
        # при котором шаблон даёт больший суммарный модуль подходящих пиков.
        def support(orientation):
            amplitudes = [
                extract_local_peak(template, times, window, orientation, polarity, sum(window) / 2,
                                   require_sign=True)[0]
                for window, polarity in zip(windows, polarities)
            ]
            return np.nansum(np.abs(amplitudes))

        sign = max((1.0, -1.0), key=support)

    if not 0 <= windows[-2][1] <= late_window[0] < late_window[1] < times[-1]:
        raise ValueError("Окно позднего пика должно находиться после N145 и внутри эпохи.")
    detected_latencies = [
        extract_local_peak(template, times, window, sign, polarity, sum(window) / 2, require_sign=True)[1]
        for window, polarity in zip(windows, polarities)
    ]
    if selected.eligible:
        detected_latencies[:2] = early_latencies
    latencies = [float(latency) if np.isfinite(latency) else None for latency in detected_latencies]
    peaks = [(window, polarity, sum(window) / 2 if latency is None else latency)
             for window, polarity, latency in zip(windows, polarities, latencies)]
    projection = weights[component - 1] * 1e6
    info = dict(component=component, sign=sign, used_fallback_windows=not bool(selected.eligible),
                windows_ms=dict(zip(PEAK_NAMES, windows)),
                template_latencies_ms=dict(zip(PEAK_NAMES, latencies)))
    return projection, peaks, info


def average_projected_epochs(epochs, batches, projection):
    """Усредняет одноканальную проекцию по эпохам каждой группы."""
    waves = np.einsum("c,nct->nt", projection, epochs.get_data(item=batches.ravel()))
    return waves.reshape(*batches.shape, len(epochs.times)).mean(axis=-2)


def condition_batches(metadata):
    """Сохраняет одинаковое число целых десяток во всех условиях человека."""
    groups = metadata.groupby(["direction", "dE"]).indices
    available = [len(groups.get(condition, ())) for condition in CONDITIONS]
    n_batches = min(available) // EPOCHS_PER_AVERAGE
    if not n_batches:
        shortage = ", ".join(f"{d} × {c}: {n}" for (d, c), n in zip(CONDITIONS, available)
                             if n < EPOCHS_PER_AVERAGE)
        raise ValueError(f"Нужно хотя бы {EPOCHS_PER_AVERAGE} эпох на условие. Доступно меньше в {shortage}.")
    n_epochs = n_batches * EPOCHS_PER_AVERAGE
    batches = np.stack([groups[cell][:n_epochs].reshape(n_batches, EPOCHS_PER_AVERAGE)
                        for cell in CONDITIONS])
    return batches, available


def subject_points(epochs, center, recording):
    """Возвращает 20 строк с амплитудами и латентностями средних сигналов одного человека."""
    batches, available = condition_batches(epochs.metadata)
    epochs.crop(tmax=(settings.LATE_PEAK_WINDOW_MS[1] + 30) / 1000)
    projection, peaks, info = fit_peak_projection(epochs[np.sort(batches.ravel())])
    averages = average_projected_epochs(epochs, batches, projection).mean(axis=1)
    times = epochs.times * 1000
    measurements = np.asarray([
        [extract_local_peak(wave, times, window, info["sign"], polarity, latency, require_sign=True)
         for window, polarity, latency in peaks]
        for wave in averages
    ])
    amplitudes = pd.DataFrame(measurements[:, :, 0], columns=AMPLITUDES)
    latencies = pd.DataFrame(measurements[:, :, 1], columns=LATENCIES)
    detected = latencies.notna().set_axis([f"{peak}_detected" for peak in PEAK_NAMES], axis=1)
    scales = amplitudes.abs().mean()
    normalized = amplitudes.div(scales.where(scales > 0)).set_axis(NORMALIZED_AMPLITUDES, axis=1)
    features = normalized.join(latencies)[FEATURES].fillna(MISSING_VALUE)

    points = pd.DataFrame(CONDITIONS, columns=["direction", "dE"])
    points = points.assign(center=center, recording=recording, available_epochs=available,
                           used_epochs=batches.shape[1] * EPOCHS_PER_AVERAGE,
                           n_averages=batches.shape[1])
    info["normalization_scales_uv"] = {
        peak: float(scales[column]) if scales[column] > 0 else None
        for peak, column in zip(PEAK_NAMES, AMPLITUDES)
    }
    return points.join(amplitudes).join(features).join(detected), info


def train_model(points):
    """Оценивает LDA по удержанным людям и обучает итоговую модель на всех."""
    x = points[FEATURES].to_numpy()
    y = points.direction.to_numpy()
    groups = points.groupby(["center", "recording"]).ngroup().to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("Для оценки с удержанным человеком нужны хотя бы два человека.")

    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    predicted = np.empty_like(y)
    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        participant = points.iloc[test[0]]
        model.fit(x[train], y[train])
        predicted[test] = model.predict(x[test])
        folds.append(dict(center=int(participant.center), recording=participant.recording,
                          n_train=len(train), n_test=len(test), accuracy=accuracy_score(y[test], predicted[test])))

    model.fit(x, y)
    matrix = pd.DataFrame(confusion_matrix(y, predicted, labels=DIRECTIONS), columns=DIRECTIONS,
                          index=pd.Index(DIRECTIONS, name="true_direction"))
    metrics = dict(n_subjects=len(folds), n_points=len(y), points_per_subject=len(CONDITIONS),
                   chance_accuracy=1 / len(DIRECTIONS), held_out_accuracy=accuracy_score(y, predicted),
                   classification_report=classification_report(y, predicted, labels=DIRECTIONS,
                                                               output_dict=True, zero_division=0),
                   folds=folds)
    return model, predicted, matrix, metrics
