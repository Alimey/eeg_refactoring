"""График качества сопоставления EEG и JSON."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from event_alignment import MATCH_TOLERANCE_MS


def plot_sync_quality(summary, residuals, output_path):
    residuals = np.asarray(residuals, dtype=float)
    p95 = summary["residual_p95_abs_ms"]
    median_signed = summary["residual_median_signed_ms"]

    figure, (axis, text_axis) = plt.subplots(
        1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": (2.15, 1)},
    )
    axis.hist(residuals, bins=50, color="#4C78A8", alpha=0.82, edgecolor="white")
    axis.axvline(-MATCH_TOLERANCE_MS, color="#C44E52", linestyle="--",
                 linewidth=1.5, label=f"Допуск ±{MATCH_TOLERANCE_MS:g} мс")
    axis.axvline(MATCH_TOLERANCE_MS, color="#C44E52", linestyle="--", linewidth=1.5)
    axis.axvline(median_signed, color="#222222", linewidth=1.7,
                 label=f"Знаковая медиана: {median_signed:.1f} мс")
    axis.axvline(-p95, color="#E6952D", linestyle=":", linewidth=1.7,
                 label=f"±P95 |ошибки|: {p95:.1f} мс")
    axis.axvline(p95, color="#E6952D", linestyle=":", linewidth=1.7)
    limit = max(MATCH_TOLERANCE_MS + 5, np.ceil(np.max(np.abs(residuals)) / 5) * 5 + 5)
    axis.set_xlim(-limit, limit)
    axis.set_xlabel("Расхождение EEG–JSON, мс")
    axis.set_ylabel("Количество событий")
    axis.set_title("Распределение временных расхождений")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, fontsize=9)

    text_axis.axis("off")
    lines = [
        "Сопоставленные события",
        f"JSON: {summary['json_matched']} / {summary['json_events']}",
        f"EEG:  {summary['eeg_matched']} / {summary['eeg_events']}",
        "",
        "Ошибка времени",
        f"Медиана |ошибки|: {summary['residual_median_abs_ms']:.1f} мс",
        f"P95 |ошибки|: {p95:.1f} мс",
        f"Максимум |ошибки|: {summary['residual_max_abs_ms']:.1f} мс",
        "",
        "Несопоставленные события",
        "             до   внутри   после",
        f"JSON {summary['json_unmatched_before']:8d}"
        f" {summary['json_unmatched_inside']:8d} {summary['json_unmatched_after']:8d}",
        f"EEG  {summary['eeg_unmatched_before']:8d}"
        f" {summary['eeg_unmatched_inside']:8d} {summary['eeg_unmatched_after']:8d}",
        "",
        "Коэффициент скорости часов",
        f"a = {summary['clock_rate_a']:.9f}",
        f"a − 1 = {summary['clock_rate_minus_one']:+.3e}",
        f"Дрейф: {summary['clock_drift_ppm']:+.2f} ppm",
        f"За час: {summary['clock_drift_ms_per_hour']:+.1f} мс",
    ]
    text_axis.text(
        0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10.5,
        linespacing=1.32, family="monospace",
    )
    figure.suptitle(
        f"Испытуемый от {summary['recording']} — center {summary['center']}",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
