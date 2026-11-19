"""Готовит по одной точке на условие и обучает общую LDA центра."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from config import CONTRASTS, DIRECTIONS
from peaks import extract_local_peak
from direction_lda.analysis import (
    EPOCHS_PER_AVERAGE, PEAK_NAMES, average_projected_epochs, fit_lda, fit_peak_projection,
)
from direction_lda.settings import LATE_PEAK_WINDOW_MS


CONDITIONS = tuple(product(DIRECTIONS, CONTRASTS))
AMPLITUDES = [f"{name}_uv" for name in PEAK_NAMES]
FEATURES = [f"{name}_normalized" for name in PEAK_NAMES]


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


def subject_points(epochs, recording):
    """Возвращает 20 строк с амплитудами средних сигналов одного человека."""
    batches, available = condition_batches(epochs.metadata)
    epochs.crop(tmax=(LATE_PEAK_WINDOW_MS[1] + 30) / 1000)
    projection, peaks, info = fit_peak_projection(epochs[np.sort(batches.ravel())])
    averages = average_projected_epochs(epochs, batches, projection).mean(axis=1)
    times = epochs.times * 1000
    amplitudes = pd.DataFrame([
        [extract_local_peak(wave, times, window, info["sign"], polarity, latency)[0]
         for window, polarity, latency in peaks]
        for wave in averages
    ], columns=AMPLITUDES)
    scales = amplitudes.abs().mean()
    normalized = amplitudes.div(scales.where(scales > 0)).set_axis(FEATURES, axis=1)

    points = pd.DataFrame(CONDITIONS, columns=["direction", "dE"])
    points = points.assign(recording=recording, available_epochs=available,
                           used_epochs=batches.shape[1] * EPOCHS_PER_AVERAGE,
                           n_averages=batches.shape[1])
    info["normalization_scales_uv"] = {
        peak: float(scales[column]) if scales[column] > 0 else None
        for peak, column in zip(PEAK_NAMES, AMPLITUDES)
    }
    return points.join(amplitudes).join(normalized), info


def train_center(points):
    """Оценивает LDA по удержанным людям и обучает итоговую модель на всех."""
    x = points[FEATURES].to_numpy()
    y = points.direction.to_numpy()
    groups = points.recording.to_numpy()
    if points.recording.nunique() < 2:
        raise ValueError("Для оценки с удержанным человеком нужны хотя бы два человека.")

    predicted = np.empty_like(y)
    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        held_out = groups[test[0]]
        try:
            model = fit_lda(x[train], y[train], FEATURES)
        except ValueError as error:
            raise ValueError(f"Удержанная запись {held_out}: {error}") from error
        predicted[test] = model.predict(x[test])
        folds.append(dict(recording=held_out, n_train=len(train), n_test=len(test),
                          accuracy=accuracy_score(y[test], predicted[test])))

    model = fit_lda(x, y, FEATURES)
    matrix = pd.DataFrame(confusion_matrix(y, predicted, labels=DIRECTIONS), columns=DIRECTIONS,
                          index=pd.Index(DIRECTIONS, name="true_direction"))
    metrics = dict(n_subjects=len(folds), n_points=len(y), points_per_subject=len(CONDITIONS),
                   chance_accuracy=1 / len(DIRECTIONS), held_out_accuracy=accuracy_score(y, predicted),
                   classification_report=classification_report(y, predicted, labels=DIRECTIONS,
                                                               output_dict=True, zero_division=0),
                   folds=folds)
    return model, predicted, matrix, metrics
