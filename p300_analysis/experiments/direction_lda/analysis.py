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


def take_epochs(pairs, singles, size, rng):
    """Отбирает эпохи и возвращает предъявления, которых отбор не затронул."""
    n_pairs = min(size // 2, len(pairs))
    n_singles = min(size - 2 * n_pairs, len(singles))
    selected = [index for group in pairs[:n_pairs] + singles[:n_singles] for index in group]
    if len(selected) < size:
        # Для нечётной квоты без одиночных эпох используется один переход пары.
        # Второй переход этой пары также исключается из дальнейшего отбора.
        selected.append(rng.choice(pairs[n_pairs]))
        n_pairs += 1
    return selected, pairs[n_pairs:], singles[n_singles:]


def split_epochs(metadata, per_condition, seed):
    """Балансирует условия и делит их по предъявлениям в пропорции около 80/20."""
    if per_condition is not None and per_condition < 2:
        raise ValueError("Лимит на условие должен быть не меньше двух эпох.")
    if len(DIRECTIONS) != 4 or len(CONTRASTS) != 5:
        raise ValueError("Для эксперимента нужны четыре направления и пять контрастов.")

    groups, rows = [], []
    metadata = metadata.reset_index(drop=True)
    for direction in DIRECTIONS:
        for contrast in CONTRASTS:
            cell = metadata[(metadata.direction == direction) & (metadata.dE == contrast)]
            presentations = list(cell.groupby("test_json_index").indices.values())
            if any(len(indices) > 2 for indices in presentations) or sum(map(len, presentations)) != len(cell):
                raise ValueError(f"Некорректная группировка эпох по предъявлениям: {direction}, dE={contrast}.")
            positions = cell.index.to_numpy()
            pairs = [positions[indices] for indices in presentations if len(indices) == 2]
            singles = [positions[indices] for indices in presentations if len(indices) == 1]
            groups.append((pairs, singles))
            rows.append(dict(direction=direction, dE=contrast, available=len(cell),
                             paired_presentations=len(pairs), single_presentations=len(singles)))

    counts = pd.DataFrame(rows)
    insufficient = counts[counts.paired_presentations + counts.single_presentations < 2]
    if not insufficient.empty:
        details = ", ".join(f"{r.direction} × {r.dE}" for r in insufficient.itertuples())
        raise ValueError(f"Для обучения и теста нужны разные предъявления в каждом условии. Проверьте {details}.")

    size = int(counts.available.min())
    if per_condition is not None:
        size = min(size, per_condition)
    # Нечётная тестовая квота требует одиночной эпохи или запаса на один
    # неиспользованный переход, если все предъявления в условии парные.
    even_test_required = ((counts.available == size) & (counts.single_presentations == 0)).any()
    step = 2 if even_test_required else 1
    test_size = min(range(step, size, step), key=lambda n: abs(5 * n - size))

    rng = np.random.default_rng(seed)
    train, test = [], []
    for pairs, singles in groups:
        pairs = [pairs[i] for i in rng.permutation(len(pairs))]
        singles = [singles[i] for i in rng.permutation(len(singles))]
        test_cell, pairs, singles = take_epochs(pairs, singles, test_size, rng)
        train_cell, _, _ = take_epochs(pairs, singles, size - test_size, rng)
        test.extend(test_cell)
        train.extend(train_cell)

    return np.sort(train), np.sort(test), counts.assign(train=size - test_size, test=test_size)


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
