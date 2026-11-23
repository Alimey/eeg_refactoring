"""Равновесные средние условий и сопоставление локальных экстремумов."""

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from analysis_scope import selected_transitions
from vep_components import settings as cfg


def transition_labels(metadata, records, directions, contrasts):
    """Та же привязка соседних переходов, что в основном загрузчике."""
    from event_filtering import label_transition
    labels = []
    for index in metadata["json_index"]:
        event = label_transition(records, int(index))
        labels.append((event["transition"], event["direction"], event["dE"])
                      if event is not None and event["direction"] in directions
                      and event["dE"] in contrasts else None)
    return labels


def cell_averages(data, labels):
    cells, counts = {}, {}
    for key in sorted({label for label in labels if label is not None}):
        indices = [i for i, label in enumerate(labels) if label == key]
        cells[key] = data[indices].mean(axis=0)
        counts[key] = len(indices)
    return cells, counts


def balanced_views(subjects, transition, directions, contrasts):
    """Одинаковые условия у всех людей; равные веса условий и людей."""
    expected = {(transition, d, c) for d in directions for c in contrasts}
    subject_cells = [subject["cells"] for subject in subjects]
    if transition == "both":
        transitions = selected_transitions(transition)
        subject_cells = []
        for subject in subjects:
            pooled = {}
            for key in expected:
                source_keys = [(mode, *key[1:]) for mode in transitions
                               if (mode, *key[1:]) in subject["cells"]]
                if source_keys:
                    pooled[key] = np.average([subject["cells"][source] for source in source_keys],
                                             weights=[subject["counts"][source] for source in source_keys],
                                             axis=0)
            subject_cells.append(pooled)
    common = expected.intersection(*(set(cells) for cells in subject_cells))
    views, selection = {}, []
    for direction in ("all", *directions):
        wanted = {key for key in expected if direction == "all" or key[1] == direction}
        keys = sorted(wanted & common)
        for key in sorted(wanted):
            selection.append({"view": direction, "transition": transition,
                              "direction": key[1], "nominal_dE": key[2],
                              "included": key in common})
        if keys:
            views[direction] = np.stack([
                np.mean([cells[key] for key in keys], axis=0) for cells in subject_cells
            ])
    return views, selection


def smooth(signal, times):
    size = max(1, int(round(cfg.SMOOTH_MS / np.median(np.diff(times)))))
    return uniform_filter1d(signal, size=size, mode="nearest")


def extrema(signal, times, polarity):
    filtered = smooth(signal, times)
    baseline = filtered[(times >= -200) & (times < 0)]
    threshold = max(cfg.MIN_PROMINENCE_UV,
                    cfg.BASELINE_SD_FACTOR * np.std(baseline))
    distance = max(1, int(round(cfg.MIN_PEAK_DISTANCE_MS / np.median(np.diff(times)))))
    indices, properties = find_peaks(polarity * filtered, prominence=threshold, distance=distance)
    keep = polarity * filtered[indices] > 0
    return indices[keep], properties["prominences"][keep]


def candidate_windows(group_roi, times):
    if cfg.CANDIDATE_WINDOWS is not None:
        windows = []
        for name, start, end, polarity in cfg.CANDIDATE_WINDOWS:
            if polarity not in (-1, 1) or not 0 <= start < end < 800:
                raise ValueError(f"Некорректное окно {name}")
            windows.append(dict(component=name, start_ms=start, end_ms=end,
                                polarity=polarity, template_ms=(start + end) / 2))
        return windows
    peaks = []
    for polarity in (1, -1):
        indices, _ = extrema(group_roi, times, polarity)
        peaks.extend((float(times[i]), polarity) for i in indices
                     if any(lo <= times[i] < hi for lo, hi in cfg.SEARCH_INTERVALS))
    peaks.sort()
    windows = []
    for i, (latency, polarity) in enumerate(peaks):
        lo, hi = next((lo, hi) for lo, hi in cfg.SEARCH_INTERVALS if lo <= latency < hi)
        start = max(lo, latency - cfg.WINDOW_HALF_MS)
        end = min(hi, latency + cfg.WINDOW_HALF_MS)
        if i:
            start = max(start, (peaks[i - 1][0] + latency) / 2)
        if i + 1 < len(peaks):
            end = min(end, (peaks[i + 1][0] + latency) / 2)
        windows.append(dict(component=f"{'P' if polarity > 0 else 'N'}{latency:.0f}",
                            start_ms=start, end_ms=end, polarity=polarity,
                            template_ms=latency))
    return windows


def spatial_correlation(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def compare_components(waves, times, roi_indices, names):
    """waves: человек × канал × время, мкВ. Пропуски сохраняются как NaN."""
    roi = waves[:, roi_indices].mean(axis=1)
    windows = candidate_windows(roi.mean(axis=0), times)
    rows, summaries, maps = [], [], {}
    for window in windows:
        component_rows, component_maps = [], []
        for name, signal, wave in zip(names, roi, waves):
            indices, prominences = extrema(signal, times, window["polarity"])
            mask = (times[indices] >= window["start_ms"]) & (times[indices] < window["end_ms"])
            indices, prominences = indices[mask], prominences[mask]
            row = dict(subject=name, **window, detected=bool(len(indices)),
                       latency_ms=np.nan, amplitude_uv=np.nan,
                       prominence_uv=np.nan, topography_r_others=np.nan)
            topography = np.full(waves.shape[1], np.nan)
            if len(indices):
                choice = int(np.argmin(abs(times[indices] - window["template_ms"])))
                latency = times[indices[choice]]
                interval = abs(times - latency) <= cfg.AMPLITUDE_HALF_MS
                topography = wave[:, interval].mean(axis=1)
                row.update(latency_ms=float(latency),
                           amplitude_uv=float(signal[interval].mean()),
                           prominence_uv=float(prominences[choice]))
            component_rows.append(row)
            component_maps.append(topography)
        component_maps = np.asarray(component_maps)
        detected = np.array([row["detected"] for row in component_rows])
        for i, row in enumerate(component_rows):
            others = detected.copy()
            others[i] = False
            if detected[i] and others.any():
                row["topography_r_others"] = spatial_correlation(
                    component_maps[i], component_maps[others].mean(axis=0))
        latencies = np.array([r["latency_ms"] for r in component_rows if r["detected"]])
        correlations = [r["topography_r_others"] for r in component_rows
                        if np.isfinite(r["topography_r_others"])]
        summaries.append(dict(**window, n_detected=int(detected.sum()), n_subjects=len(names),
                              latency_median_ms=float(np.median(latencies)) if len(latencies) else np.nan,
                              latency_q25_ms=float(np.percentile(latencies, 25)) if len(latencies) else np.nan,
                              latency_q75_ms=float(np.percentile(latencies, 75)) if len(latencies) else np.nan,
                              topography_r_median=float(np.median(correlations)) if correlations else np.nan))
        maps[window["component"]] = component_maps
        rows.extend(component_rows)
    columns = ["subject", "component", "start_ms", "end_ms", "polarity", "template_ms",
               "detected", "latency_ms", "amplitude_uv", "prominence_uv", "topography_r_others"]
    summary_columns = ["component", "start_ms", "end_ms", "polarity", "template_ms",
                       "n_detected", "n_subjects", "latency_median_ms", "latency_q25_ms",
                       "latency_q75_ms", "topography_r_median"]
    return windows, pd.DataFrame(rows, columns=columns), pd.DataFrame(summaries, columns=summary_columns), maps
