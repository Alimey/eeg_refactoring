"""Готовит по одной точке на условие и обучает общую LDA центра."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

from component_selection import select_component
from config import CONTRASTS, DIRECTIONS
from peaks import extract_local_peak, make_adaptive_peak_windows
from xdawn import fit_xdawn
from direction_lda import settings


EPOCHS_PER_AVERAGE = 10
PEAK_NAMES = ("p100", "n145", "late_positive")
CONDITIONS = tuple(product(DIRECTIONS, CONTRASTS))
AMPLITUDES = [f"{name}_uv" for name in PEAK_NAMES]
FEATURES = [f"{name}_normalized" for name in PEAK_NAMES]


def fit_peak_projection(train_epochs):
    """Определяет одноканальную проекцию и окна трёх пиков по заданным эпохам."""
    weights, _ = fit_xdawn(train_epochs)
    component, candidates, templates = select_component(train_epochs, weights)
    selected = candidates.loc[candidates.selected].iloc[0]
    sign = float(selected.sign)
    early_latencies = (float(selected.p100_time_ms), float(selected.n145_time_ms))
    early_windows = make_adaptive_peak_windows(*early_latencies)
    late_window = settings.LATE_PEAK_WINDOW_MS
    times = train_epochs.times * 1000
    if not early_windows[1][1] <= late_window[0] < late_window[1] < times[-1]:
        raise ValueError("Окно позднего пика должно находиться после N145 и внутри эпохи.")
    midpoint = sum(late_window) / 2
    _, late_latency = extract_local_peak(templates[component - 1], times, late_window, sign, 1, midpoint)
    if not np.isfinite(late_latency):
        raise ValueError("На среднем ERP обучающей выборки отсутствует локальный максимум в позднем окне.")

    windows = (*early_windows, late_window)
    latencies = (*early_latencies, late_latency)
    peaks = list(zip(windows, (1, -1, 1), latencies))
    projection = weights[component - 1] * 1e6
    info = dict(component=component, sign=sign, windows_ms=dict(zip(PEAK_NAMES, windows)),
                template_latencies_ms=dict(zip(PEAK_NAMES, latencies)))
    return projection, peaks, info


def average_projected_epochs(epochs, batches, projection):
    """Усредняет одноканальную проекцию по эпохам каждой группы."""
    waves = np.einsum("c,nct->nt", projection, epochs.get_data(item=batches.ravel()))
    return waves.reshape(*batches.shape, len(epochs.times)).mean(axis=-2)


def fit_lda(train_features, y_train, feature_names):
    """Обучает LDA со shrinkage и заполнением пропусков по train."""
    has_values = np.isfinite(train_features).any(axis=0)
    if not has_values.all():
        missing = ", ".join(np.asarray(feature_names)[~has_values])
        raise ValueError(f"В обучающей выборке нет измерений для признаков: {missing}.")
    model = make_pipeline(SimpleImputer(strategy="median"),
                          LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    return model.fit(train_features, y_train)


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
    epochs.crop(tmax=(settings.LATE_PEAK_WINDOW_MS[1] + 30) / 1000)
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
