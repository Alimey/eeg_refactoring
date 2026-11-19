"""Разбиение по предъявлениям, выделение пиков и оценка LDA."""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

from component_selection import select_component
from config import CONTRASTS, DIRECTIONS
from peaks import extract_local_peak, make_adaptive_peak_windows
from xdawn import fit_xdawn
from direction_lda import settings


PEAK_NAMES = ("p100", "n145", "late_positive")
FEATURES = [f"{peak}_{measure}" for peak in PEAK_NAMES for measure in ("uv", "ms")]


def split_epochs(metadata, per_condition, seed):
    """Возвращает позиционные индексы эпох с пропорцией 80/20 в каждом условии."""
    if per_condition <= 0 or per_condition % 10:
        raise ValueError("Число эпох на условие должно быть положительным и кратным 10.")
    if len(DIRECTIONS) != 4 or len(CONTRASTS) != 5:
        raise ValueError("Для эксперимента нужны четыре направления и пять контрастов.")

    rng = np.random.default_rng(seed)
    train_size = 4 * per_condition // 5
    train, test, rows = [], [], []
    metadata = metadata.reset_index(drop=True)
    for direction in DIRECTIONS:
        for contrast in CONTRASTS:
            cell = metadata[(metadata.direction == direction) & (metadata.dE == contrast)]
            presentations = cell.groupby("test_json_index")
            sizes = presentations.size()
            pairs = sizes[sizes == 2].index.to_numpy()
            singles = sizes[sizes == 1].index.to_numpy()
            rows.append(dict(direction=direction, dE=contrast, available=len(cell),
                             paired_presentations=len(pairs), single_presentations=len(singles)))
            if len(cell) < per_condition:
                continue
            if not sizes.isin([1, 2]).all() or sizes.sum() != len(cell):
                raise ValueError(f"Некорректная группировка эпох по предъявлениям: {direction}, dE={contrast}.")

            # Два перехода одного Test остаются вместе. Одиночные эпохи нужны,
            # только если полных пар недостаточно для заданного размера.
            pair_count = min(len(pairs), per_condition // 2)
            chosen_pairs = rng.permutation(pairs)[:pair_count]
            single_count = per_condition - 2 * pair_count
            chosen_singles = rng.permutation(singles)[:single_count]
            units = [(key,) for key in chosen_pairs]
            units.extend(zip(chosen_singles[::2], chosen_singles[1::2]))
            for rank, i in enumerate(rng.permutation(len(units))):
                target = train if 2 * rank < train_size else test
                for key in units[i]:
                    target.extend(presentations.get_group(key).index)

    counts = pd.DataFrame(rows)
    shortage = counts[counts.available < per_condition]
    if not shortage.empty:
        details = ", ".join(f"{r.direction} × {r.dE}: {r.available}" for r in shortage.itertuples())
        raise ValueError(f"Требуется {per_condition} эпох в каждом условии. Доступно меньше в {details}.")
    return np.sort(train), np.sort(test), counts.assign(train=train_size, test=per_condition - train_size)


def peak_features(epochs, train, test):
    """Обучает xDAWN и выбирает окна по ERP обучающей выборки."""
    train_epochs = epochs[train]
    weights, _ = fit_xdawn(train_epochs)
    component, candidates, templates = select_component(train_epochs, weights)
    selected = candidates.loc[candidates.selected].iloc[0]
    sign = float(selected.sign)
    early_latencies = (float(selected.p100_time_ms), float(selected.n145_time_ms))
    early_windows = make_adaptive_peak_windows(*early_latencies)
    late_window = settings.LATE_PEAK_WINDOW_MS
    times = epochs.times * 1000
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
    del train_epochs

    features = []
    for indices in (train, test):
        waves = np.einsum("c,nct->nt", projection, epochs.get_data(item=indices))
        features.append(np.asarray([
            [value for window, polarity, latency in peaks
             for value in extract_local_peak(wave, times, window, sign, polarity, latency)]
            for wave in waves
        ]))
    info = dict(component=component, sign=sign, windows_ms=dict(zip(PEAK_NAMES, windows)),
                template_latencies_ms=dict(zip(PEAK_NAMES, latencies)))
    return features[0], features[1], info


def classify(train_features, test_features, y_train, y_test):
    """Оценивает удержанную выборку с медианным заполнением по train."""
    has_values = np.isfinite(train_features).any(axis=0)
    if not has_values.all():
        missing = ", ".join(np.asarray(FEATURES)[~has_values])
        raise ValueError(f"В обучающей выборке нет измерений для признаков: {missing}.")
    model = make_pipeline(SimpleImputer(strategy="median"),
                          LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    model.fit(train_features, y_train)
    predictions = model.predict(test_features)
    metrics = dict(
        n_train=len(y_train),
        n_test=len(y_test),
        accuracy=accuracy_score(y_test, predictions),
        chance_accuracy=1 / len(DIRECTIONS),
        classification_report=classification_report(
            y_test, predictions, labels=DIRECTIONS, output_dict=True, zero_division=0,
        ),
        missing_train=dict(zip(FEATURES, np.isnan(train_features).sum(axis=0).tolist())),
        missing_test=dict(zip(FEATURES, np.isnan(test_features).sum(axis=0).tolist())),
        train_medians=dict(zip(FEATURES, model.named_steps["simpleimputer"].statistics_.tolist())),
    )
    matrix = pd.DataFrame(confusion_matrix(y_test, predictions, labels=DIRECTIONS),
                          index=pd.Index(DIRECTIONS, name="true_direction"), columns=DIRECTIONS)
    return predictions, matrix, metrics
