"""Подвыборки целых пар, повторные оценки SNR и проверка xDAWN по времени."""

import hashlib

import mne
import numpy as np
import pandas as pd

from config import CONTRASTS, DIRECTIONS
from xdawn import fit_xdawn
from snr_analysis.events import epoch_indices, split_temporally
from snr_analysis.metrics import (
    as_db, lag1_pair_correlation, peak_template, split_snr, waveform_metrics,
)


def seed_for(seed, *labels):
    digest = hashlib.sha256("|".join(map(str, labels)).encode()).digest()
    return np.random.SeedSequence([seed, *np.frombuffer(digest[:16], dtype="<u4").tolist()])


def sizes(n_pairs, requested):
    maximum = 4 * (n_pairs // 2)
    return sorted({n for n in requested if n <= maximum} | ({maximum} if maximum >= 4 else set()))


def signal_window(times, settings):
    start, end = settings.signal_window_ms
    mask = (times >= start) & (times <= end)
    if times[0] > start or times[-1] < end or mask.sum() < 3:
        raise ValueError(f"Эпохи не покрывают окно SNR {start:g}–{end:g} мс")
    return mask


def fit_model(epochs, settings, component=None, overrides=None):
    with mne.use_log_level("WARNING"):
        filters, _ = fit_xdawn(epochs)
    norms = np.linalg.norm(filters, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Некорректные веса xDAWN")
    filters = filters / norms[:, None]
    average = epochs.get_data().mean(axis=0) * 1e6
    times = epochs.times * 1000.
    window = signal_window(times, settings)
    templates = [peak_template(weights @ average, times, overrides) for weights in filters]
    if component is None:
        data = epochs.get_data()[:, :, window] * 1e6
        scores = []
        for weights, template in zip(filters, templates):
            projected = np.einsum("c,nct->nt", weights, data)
            noise = np.mean(np.var(projected, axis=0, ddof=1))
            power = np.mean(projected.mean(axis=0) ** 2)
            scores.append(power / noise if noise > 0 and template is not None else -np.inf)
        component = int(np.argmax(scores)) + 1
    if not 1 <= component <= len(filters):
        raise ValueError(f"Недоступная компонента xDAWN: {component}")
    return filters[component - 1], templates[component - 1], component


def project_pairs(epochs_data, pairs, weights):
    projected = np.einsum("c,nct->nt", weights, epochs_data) * 1e6
    return (projected[pairs.ref_epoch.to_numpy(dtype=int)]
            + projected[pairs.test_epoch.to_numpy(dtype=int)]) / 2


GROUP_COLUMNS = ["center", "recording", "stage", "fold", "model_repeat", "train_n",
                 "training_epochs_total", "component", "direction", "dE_nominal", "dE",
                 "n", "sampling", "noise_split", "available_epochs", "reference_epochs"]


def summarize(rows):
    frame = pd.DataFrame(rows)
    result = []
    for keys, group in frame.groupby(GROUP_COLUMNS, sort=False, dropna=False):
        row = dict(zip(GROUP_COLUMNS, keys))
        linear = group.snr_linear.to_numpy()
        finite = linear[np.isfinite(linear)]
        row.update({
            "repeats": len(group), "valid_noise_fraction": len(finite) / len(group),
            "unresolved_fraction": float(group.unresolved.mean()),
            "both_peak_rate": float(group.both_found.mean()),
            "p_peak_rate": float(group.p_found.mean()),
            "n_peak_rate": float(group.n_found.mean()),
            "lag1_pair_r": float(group.lag1_pair_r.iloc[0]),
        })
        for quantile, name in ((.05, "q05"), (.5, "median"), (.95, "q95")):
            value = float(np.quantile(finite, quantile)) if len(finite) else np.nan
            row[f"snr_linear_{name}"] = value
            row[f"snr_db_{name}"] = as_db(value)
        for column in ("shape_r", "rmse_uV", "p_amp", "n_amp", "p_latency", "n_latency",
                       "p_amp_error", "n_amp_error", "p_latency_error", "n_latency_error"):
            values = group[column].to_numpy()
            valid = values[np.isfinite(values)]
            row[f"{column}_median"] = float(np.median(valid)) if len(valid) else np.nan
            if column.endswith("_error"):
                row[f"{column}_abs_median"] = float(np.median(np.abs(valid))) if len(valid) else np.nan
                row[f"{column}_valid_fraction"] = len(valid) / len(values)
        result.append(row)
    return result


def analyze_curve(signals, pairs, times, template, reference, reference_template,
                  context, settings, repeats, seed_labels, raw_sink,
                  samplings=("random", "first", "last")):
    ns = sizes(len(pairs), settings.n_values)
    if not ns:
        return [], []
    rng = np.random.default_rng(seed_for(settings.seed, *seed_labels))
    window = signal_window(times, settings)
    lag1 = lag1_pair_correlation(signals, window)
    pair_ids = pairs.pair_id.to_numpy(dtype=int)
    rows, examples = [], []
    fixed_metrics = {}
    for repeat in range(repeats):
        permutation = rng.permutation(len(signals))
        for sampling in samplings:
            for n in ns:
                count = n // 2
                if sampling == "random":
                    selected = permutation[:count]
                elif sampling == "first":
                    selected = np.arange(count)
                elif sampling == "last":
                    selected = np.arange(len(signals) - count, len(signals))
                else:
                    raise ValueError(f"Неизвестный способ отбора: {sampling}")
                # Для first/last ERP фиксирован, меняется только разбиение для оценки шума.
                order = selected if sampling == "random" else rng.permutation(selected)
                first, second = order[:count // 2], order[count // 2:]
                a, b = signals[first].mean(axis=0), signals[second].mean(axis=0)
                erp = (a + b) / 2
                cache_key = sampling, n
                if sampling == "random" or cache_key not in fixed_metrics:
                    metrics = waveform_metrics(erp, reference, times, window, template, reference_template)
                    if sampling != "random":
                        fixed_metrics[cache_key] = metrics
                else:
                    metrics = fixed_metrics[cache_key]
                row = {**context, "n": n, "repeat": repeat, "sampling": sampling,
                       "noise_split": "random_pairs", "available_epochs": len(signals) * 2,
                       "lag1_pair_r": lag1, **split_snr(a, b, window), **metrics}
                raw_sink(row, pair_ids[first], pair_ids[second])
                rows.append(row)
                if repeat == 0 and sampling in ("first", "last"):
                    ordered = np.sort(selected)
                    first, second = ordered[:count // 2], ordered[count // 2:]
                    blocked = {**row, "repeat": -1, "noise_split": "early_late", **split_snr(
                        signals[first].mean(axis=0), signals[second].mean(axis=0), window)}
                    raw_sink(blocked, pair_ids[first], pair_ids[second])
                    rows.append(blocked)
                    if sampling == "first":
                        examples.append({**context, "n": n, "times": times,
                                         "erp": erp * (template.sign if template else 1.)})
    return summarize(rows), examples


def evaluate_cells(epochs_data, pairs, weights, template, reference_weights, reference_template,
                   times, contrasts, context, settings, repeats, raw_sink, samplings):
    signals = project_pairs(epochs_data, pairs, weights)
    reference_signals = project_pairs(epochs_data, pairs, reference_weights)
    summaries, examples = [], []
    cells = list(pairs.groupby(["direction", "dE_nominal"], sort=True))
    for cell_number, ((direction, nominal), cell) in enumerate(cells, 1):
        if direction not in DIRECTIONS or nominal not in CONTRASTS:
            continue
        print(f"    {context['stage']} {cell_number}/{len(cells)}: {direction}, "
              f"метка dE={nominal:g}, {repeats} повторов", flush=True)
        indices = pairs.index.get_indexer(cell.index)
        reference = reference_signals[indices].mean(axis=0)
        cell_context = {**context, "direction": direction, "dE_nominal": float(nominal),
                        "dE": contrasts[(direction, nominal)], "reference_epochs": 2 * len(cell)}
        seed_labels = (context["center"], context["recording"], context["stage"],
                       context["fold"], context["model_repeat"], direction, nominal)
        # Без train_n в seed: одинаковые проверочные наборы для разных обучающих N.
        rows, curves = analyze_curve(
            signals[indices], cell, times, template, reference, reference_template,
            cell_context, settings, repeats, seed_labels, raw_sink, samplings)
        summaries.extend(rows)
        examples.extend(curves)
    return summaries, examples


def cross_validate(epochs, pairs, contrasts, base_context, settings, raw_sink, report):
    data, times = epochs.get_data(), epochs.times * 1000.
    results = []
    expected_cells = {(d, float(c)) for d in DIRECTIONS for c in CONTRASTS}
    for fold, training, testing in split_temporally(
            pairs, epochs.tmin, epochs.tmax, settings.cv_guard_seconds):
        counts = training.groupby(["direction", "dE_nominal"]).size()
        if set(counts.index) != expected_cells or counts.min() < 2 or testing.empty:
            report.append({"stage": "held_out", "fold": fold, "status": "skipped",
                           "reason": "Недостаточно полных пар каждого условия после временного зазора"})
            print(f"  {fold}: независимая проверка пропущена — недостаточно пар после зазора", flush=True)
            continue
        ns = sizes(int(counts.min()), settings.n_values)
        for model_repeat in range(settings.cv_model_repeats):
            ordered = []
            for (direction, nominal), cell in training.groupby(["direction", "dE_nominal"]):
                rng = np.random.default_rng(seed_for(settings.seed, base_context["center"], base_context["recording"],
                                                     fold, model_repeat, direction, nominal, "train"))
                ordered.append(rng.permutation(cell.index.to_numpy()))
            reference_weights = reference_template = None
            for train_n in reversed(ns):
                print(f"  xDAWN: {fold}, обучение {train_n} эпох/условие, "
                      f"повтор модели {model_repeat + 1}/{settings.cv_model_repeats}", flush=True)
                selected = training.loc[np.concatenate([ids[:train_n // 2] for ids in ordered])]
                try:
                    weights, template, component = fit_model(epochs[epoch_indices(selected)], settings)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    report.append({"stage": "held_out", "fold": fold, "train_n": train_n,
                                   "model_repeat": model_repeat, "status": "failed", "reason": str(error)})
                    print(f"  {fold}, обучение N={train_n}: ошибка модели — {error}", flush=True)
                    # Нельзя заменить отсутствующий полный обучающий эталон меньшей моделью.
                    if train_n == max(ns):
                        break
                    continue
                if reference_weights is None:
                    reference_weights, reference_template = weights, template
                context = {**base_context, "stage": "held_out", "fold": fold,
                           "model_repeat": model_repeat, "train_n": train_n,
                           "training_epochs_total": 2 * len(selected), "component": component}
                report.append({**context, "status": "ok", "training_pair_ids": selected.pair_id.tolist(),
                               "testing_pair_ids": testing.pair_id.tolist(),
                               "weights": weights.tolist(), "peak_template": vars(template) if template else None})
                rows, _ = evaluate_cells(
                    data, testing, weights, template, reference_weights, reference_template,
                    times, contrasts, context, settings, settings.cv_resamples, raw_sink, ("random", "first"))
                results.extend(rows)
    return results


def add_comparisons(summary, settings):
    summary = summary.copy()
    keys = ["center", "recording", "stage", "fold", "model_repeat", "direction",
            "dE_nominal", "sampling", "noise_split"]
    summary["snr_loss_db"] = np.nan
    summary["passes_thresholds"] = False
    for _, indices in summary.groupby(keys, dropna=False).groups.items():
        group = summary.loc[indices]
        baseline = group.sort_values(["train_n", "n"]).iloc[-1]
        summary.loc[indices, "snr_loss_db"] = baseline.snr_db_median - group.snr_db_median
        passed = ((summary.loc[indices, "snr_loss_db"] <= settings.max_loss_db)
                  & (group.both_peak_rate >= settings.min_peak_rate)
                  & (group.valid_noise_fraction == 1.)
                  & (group.unresolved_fraction <= 1. - settings.min_peak_rate + 1e-12)
                  & (group.p_latency_error_abs_median <= settings.max_latency_error_ms)
                  & (group.n_latency_error_abs_median <= settings.max_latency_error_ms)
                  & (group.p_latency_error_valid_fraction >= settings.min_peak_rate)
                  & (group.n_latency_error_valid_fraction >= settings.min_peak_rate))
        summary.loc[indices, "passes_thresholds"] = passed
    return summary


def candidates(summary, settings):
    """Кандидаты по отдельным условиям; пропущенный CV не даёт рекомендации."""
    rows = []
    cells = ["center", "recording", "direction", "dE_nominal", "dE"]
    for key, cell in summary.groupby(cells):
        row = dict(zip(cells, key))
        fixed = cell[(cell.stage == "fixed_filter") & (cell.noise_split == "random_pairs")]
        passing = [int(n) for n, group in fixed.groupby("n")
                   if {"random", "first", "last"}.issubset(set(group.sampling)) and group.passes_thresholds.all()]
        row["fixed_filter_candidate_n"] = min(passing) if passing else np.nan
        row["held_out_candidate_usable_epochs"] = np.nan
        row["held_out_train_n"] = np.nan
        row["held_out_average_n"] = np.nan
        held = cell[(cell.stage == "held_out") & (cell.noise_split == "random_pairs")]
        options = []
        for (train_n, n), group in held.groupby(["train_n", "n"]):
            coverage = set(zip(group.fold, group.model_repeat, group.sampling))
            required = {(fold, repeat, sample) for fold in ("early_to_late", "late_to_early")
                        for repeat in range(settings.cv_model_repeats) for sample in ("random", "first")}
            if coverage == required and group.passes_thresholds.all():
                options.append((int(train_n + n), int(train_n), int(n)))
        if options:
            total, train, average = min(options)
            row.update(held_out_candidate_usable_epochs=total, held_out_train_n=train, held_out_average_n=average)
        row["status"] = "held_out_candidate" if options else "no_validated_candidate"
        rows.append(row)
    return pd.DataFrame(rows)
