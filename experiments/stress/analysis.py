"""Амплитуды по цветовым условиям и сравнения STRESS."""

from itertools import product

import numpy as np

from component_selection import select_component
from config import CONTRASTS, DIRECTIONS, SUBJECT_COMPONENTS
from epoch_count_analysis.correlations import extract_peak_samples, prepare_peak_windows
from stress.metrics import amplitude_stress, normalize_response
from xdawn import fit_xdawn


CONDITIONS = tuple(product(DIRECTIONS, CONTRASTS))
PEAKS = {"amp": "P100", "neg_amp": "N145"}


def split_presentations(presentation_ids, rng):
    """Разбиение без пересечения предъявлений с балансом по числу эпох."""
    _, group = np.unique(presentation_ids, return_inverse=True)
    counts = np.bincount(group)
    order = rng.permutation(len(counts))
    order = order[np.argsort(-counts[order], kind="stable")]
    assignment = np.empty(len(counts), dtype=int)
    sizes = [0, 0]
    for index in order:
        half = int(sizes[1] < sizes[0])
        assignment[index] = half
        sizes[half] += counts[index]
    return assignment[group]


def measure_record(epochs, center, index, recording, inter, intra, seed):
    """Одна компонента и одни окна пиков для полной записи и обеих половин."""
    weights, _ = fit_xdawn(epochs)
    component, _, _ = select_component(epochs, weights, SUBJECT_COMPONENTS.get((center, index)))
    projected = np.einsum("c,nct->nt", weights[component - 1], epochs.get_data(copy=False)) * 1e6
    times = epochs.times * 1000
    windows = prepare_peak_windows(projected.mean(axis=0), times, (center, index))
    metadata = epochs.metadata
    presentation_ids = metadata.test_json_index.to_numpy()
    samples, counts = [], []
    for condition_index, (direction, contrast) in enumerate(CONDITIONS):
        selected = ((metadata.direction == direction) & (metadata.dE == contrast)).to_numpy()
        signals = projected[selected]
        averages = [signals.mean(axis=0) if len(signals) else None] if inter else []
        sizes = [len(signals)]
        if intra:
            rng = np.random.default_rng(np.random.SeedSequence([seed, center, index, condition_index]))
            halves = split_presentations(presentation_ids[selected], rng)
            for half in (0, 1):
                subset = signals[halves == half]
                sizes.append(len(subset))
                averages.append(subset.mean(axis=0) if len(subset) else None)
        samples.append(extract_peak_samples(averages, times, windows))
        counts.append(sizes)

    values = {}
    for field, peak in PEAKS.items():
        amplitudes = np.stack([sample[field] for sample in samples], axis=1)
        # N145 представлен с обратным знаком, как в основном анализе STRESS.
        signed = amplitudes if field == "amp" else -amplitudes
        values[peak] = {}
        if inter:
            values[peak]["full"] = normalize_response(signed[0])
        if intra:
            halves = signed[-2:]
            paired = np.isfinite(halves).all(axis=0)
            scale_values = halves[:, paired]
            values[peak]["halves"] = normalize_response(halves, scale_values)
    return dict(center=center, recording=recording, component=component,
                values=values, counts=np.asarray(counts))


def compare_records(records, kind):
    """Сводка по участникам и пары нормированных амплитуд для каждого пика."""
    inter = kind == "interobserver"
    if inter and len(records) < 2:
        raise ValueError("Для межиндивидуального STRESS нужны минимум два участника")

    individual, pairs = [], []
    for peak in PEAKS.values():
        if inter:
            amplitudes = np.stack([record["values"][peak]["full"] for record in records])
        for index, record in enumerate(records):
            identity = {key: record[key] for key in ("center", "recording", "component")}
            if inter:
                first = amplitudes[index]
                others = np.delete(amplitudes, index, axis=0)
                valid = np.isfinite(others)
                reference_counts = valid.sum(axis=0)
                reference = np.divide(
                    np.where(valid, others, 0).sum(axis=0), reference_counts,
                    out=np.full(first.shape, np.nan), where=reference_counts > 0,
                )
            else:
                first, reference = record["values"][peak]["halves"]
            paired = np.isfinite(first) & np.isfinite(reference)
            row = dict(**identity, peak=peak, **amplitude_stress(first[paired], reference[paired]))
            if inter:
                row["n_reference_subjects"] = len(records) - 1
            individual.append(row)
            for condition_index, (direction, contrast) in enumerate(CONDITIONS):
                counts = record["counts"][condition_index]
                row = dict(**identity, peak=peak, direction=direction, nominal_dE=contrast,
                           amplitude=first[condition_index],
                           reference_amplitude=reference[condition_index],
                           available_epochs=counts[0])
                if inter:
                    row["reference_subjects"] = reference_counts[condition_index]
                else:
                    row.update(first_half_epochs=counts[1], second_half_epochs=counts[2])
                pairs.append(row)
    return individual, pairs
