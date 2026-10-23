"""Расчёт показателей качества сопоставления событий."""

import numpy as np
import pandas as pd


def _unmatched_positions(count, matched_indices):
    matched = np.asarray(matched_indices, dtype=int)
    if not len(matched):
        raise ValueError("Нет сопоставленных событий.")
    all_indices = np.arange(count)
    unmatched = np.setdiff1d(all_indices, matched, assume_unique=True)
    position = np.where(
        unmatched < matched[0],
        "before",
        np.where(unmatched > matched[-1], "after", "inside"),
    )
    counts = {
        name: int(np.count_nonzero(position == name))
        for name in ("before", "inside", "after")
    }
    return unmatched, position, counts


def synchronization_metrics(center, recording, eeg_ms, json_ms, alignment):
    """Возвращает итоговую строку, пары и несопоставленные события."""
    eeg_ms = np.asarray(eeg_ms, dtype=float)
    json_ms = np.asarray(json_ms, dtype=float)
    residual = np.asarray(alignment.residual_ms, dtype=float)
    absolute = np.abs(residual)

    eeg_unmatched, eeg_positions, eeg_counts = _unmatched_positions(
        len(eeg_ms), alignment.eeg_indices,
    )
    json_unmatched, json_positions, json_counts = _unmatched_positions(
        len(json_ms), alignment.json_indices,
    )
    rate = float(alignment.clock_rate)
    summary = {
        "center": center,
        "recording": recording,
        "eeg_events": len(eeg_ms),
        "json_events": len(json_ms),
        "eeg_matched": len(alignment.eeg_indices),
        "json_matched": len(alignment.json_indices),
        "residual_median_signed_ms": float(np.median(residual)),
        "residual_median_abs_ms": float(np.median(absolute)),
        "residual_p95_abs_ms": float(np.percentile(absolute, 95)),
        "residual_max_abs_ms": float(np.max(absolute)),
        "clock_rate_a": rate,
        "clock_rate_minus_one": rate - 1.0,
        "clock_drift_ppm": (rate - 1.0) * 1e6,
        "clock_drift_ms_per_hour": (rate - 1.0) * 3_600_000.0,
    }
    for source, counts in (("eeg", eeg_counts), ("json", json_counts)):
        for position, count in counts.items():
            summary[f"{source}_unmatched_{position}"] = count

    pairs = pd.DataFrame({
        "center": center,
        "recording": recording,
        "eeg_index": alignment.eeg_indices,
        "json_index": alignment.json_indices,
        "eeg_time_ms": eeg_ms[alignment.eeg_indices],
        "json_time_ms": json_ms[alignment.json_indices],
        "residual_ms": residual,
        "absolute_residual_ms": absolute,
    })
    unmatched = pd.concat([
        pd.DataFrame({
            "center": center,
            "recording": recording,
            "source": source,
            "event_index": indices,
            "time_ms": times[indices],
            "position": positions,
        })
        for source, indices, positions, times in (
            ("EEG", eeg_unmatched, eeg_positions, eeg_ms),
            ("JSON", json_unmatched, json_positions, json_ms),
        )
    ], ignore_index=True)
    return summary, pairs, unmatched
