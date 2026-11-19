"""Поиск пары ранних VEP и локальных пиков в индивидуальных окнах."""

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from config import (
    NEG_HALF_WINDOW_MS,
    NEG_TEMPLATE_END,
    P100_HALF_WINDOW_MS,
    P100_TEMPLATE_WINDOW,
    PEAK_MAX_GAP_MS,
    PEAK_MAX_REBOUND,
    PEAK_MIN_GAP_MS,
    PEAK_SMOOTH_MS,
    PEAK_WINDOW_GAP_MS,
)


def _smooth_peak_signal(data_uV, times_ms):
    """Лёгкое Gaussian-сглаживание только для устойчивого поиска латентности."""
    if len(times_ms) < 2:
        return np.asarray(data_uV, dtype=float)
    dt_ms = float(np.median(np.diff(times_ms)))
    sigma_samples = max(0.5, (PEAK_SMOOTH_MS / 2.355) / dt_ms)
    return gaussian_filter1d(np.asarray(data_uV, dtype=float), sigma=sigma_samples)


def _all_local_extrema(signal, polarity):
    """Индексы локальных максимумов (+1) или минимумов (-1) и prominence."""
    target = signal if polarity > 0 else -signal
    idx, props = find_peaks(target, prominence=0)
    prominences = props.get("prominences", np.zeros(len(idx), dtype=float))
    return idx, prominences


def _intermediate_rebound(y, p_i, n_i, max_idx):
    """Наибольший подъём сигнала между P100 и негативным пиком."""
    inner = max_idx[(max_idx > p_i) & (max_idx < n_i)]
    return max((float(y[m] - y[p_i:m].min()) for m in inner), default=0.0)


def detect_subject_peak_pair(data_uV, times_ms, signs=(1.0, -1.0)):
    """
    Выбирает знак компоненты и пару P100 → негативный пик по среднему ERP.

    Пары локальных экстремумов оцениваются по размаху и prominence.
    Негативный пик должен быть первым заметным минимумом после P100:
    пары с промежуточным подъёмом больше PEAK_MAX_REBOUND от размаха
    P100 → негативный пик отбрасываются. signs — допустимые знаки компоненты;
    (1.0,) — знак уже известен и не подбирается.
    """
    smoothed = _smooth_peak_signal(data_uV, times_ms)
    best = None

    for sign in signs:
        y = smoothed * sign
        p_idx_all, p_prom_all = _all_local_extrema(y, +1)
        n_idx_all, n_prom_all = _all_local_extrema(y, -1)

        p_keep = (
            (times_ms[p_idx_all] > P100_TEMPLATE_WINDOW[0]) &
            (times_ms[p_idx_all] < P100_TEMPLATE_WINDOW[1])
        )
        p_idx = p_idx_all[p_keep]
        p_prom = p_prom_all[p_keep]

        for p_i, p_pr in zip(p_idx, p_prom):
            p_t = float(times_ms[p_i])
            n_lo = p_t + PEAK_MIN_GAP_MS
            n_hi = min(float(NEG_TEMPLATE_END), p_t + PEAK_MAX_GAP_MS)
            n_keep = (times_ms[n_idx_all] > n_lo) & (times_ms[n_idx_all] < n_hi)

            for n_i, n_pr in zip(n_idx_all[n_keep], n_prom_all[n_keep]):
                excursion = float(y[p_i] - y[n_i])
                if _intermediate_rebound(y, p_i, n_i, p_idx_all) > PEAK_MAX_REBOUND * excursion:
                    continue
                score = excursion + 0.25 * float(p_pr + n_pr)
                if best is None or score > best[0]:
                    best = (score, sign, int(p_i), int(n_i))

    if best is None:
        raise RuntimeError(
            "Не удалось найти последовательность локальных пиков P100 -> negative "
            f"в диапазоне {P100_TEMPLATE_WINDOW[0]}-{NEG_TEMPLATE_END} мс. "
            "Посмотрите средний ERP этого испытуемого и при необходимости "
            "расширьте P100_TEMPLATE_WINDOW / NEG_TEMPLATE_END."
        )

    _, sign, p_i, n_i = best
    return sign, float(times_ms[p_i]), float(times_ms[n_i])


def make_adaptive_peak_windows(p100_latency, neg_latency):
    """Строит два узких неперекрывающихся окна вокруг шаблонных пиков."""
    midpoint = 0.5 * (p100_latency + neg_latency)
    half_gap = 0.5 * PEAK_WINDOW_GAP_MS

    p_window = (
        max(P100_TEMPLATE_WINDOW[0], p100_latency - P100_HALF_WINDOW_MS),
        min(p100_latency + P100_HALF_WINDOW_MS, midpoint - half_gap),
    )
    n_window = (
        max(neg_latency - NEG_HALF_WINDOW_MS, midpoint + half_gap),
        min(neg_latency + NEG_HALF_WINDOW_MS, NEG_TEMPLATE_END),
    )

    if p_window[1] <= p_window[0] or n_window[1] <= n_window[0]:
        raise RuntimeError(
            f"Некорректные автоокна: P100={p_window}, negative={n_window}. "
            "Уменьшите PEAK_WINDOW_GAP_MS или half-window параметры."
        )
    return p_window, n_window


def extract_local_peak(data_uV, times_ms, window, sign, polarity, template_latency, *, require_sign=False):
    """
    Возвращает амплитуду и латентность локального пика внутри окна.

    Латентность определяется по сглаженному сигналу, амплитуда — по исходному.
    При отсутствии подходящего экстремума возвращает NaN, NaN.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan, np.nan

    oriented = np.asarray(data_uV, dtype=float) * sign
    smoothed = _smooth_peak_signal(oriented, times_ms)
    idx_all, prom_all = _all_local_extrema(smoothed, polarity)

    keep = (times_ms[idx_all] > window[0]) & (times_ms[idx_all] < window[1])
    if require_sign:
        keep &= polarity * oriented[idx_all] > 0
    idx = idx_all[keep]
    prom = prom_all[keep]
    if len(idx) == 0:
        return np.nan, np.nan

    # При близкой prominence выбирается экстремум ближе к шаблонной латентности.
    max_prom = float(np.max(prom))
    near_best = np.flatnonzero(prom >= max_prom - max(1e-12, 0.02 * max_prom))
    distances = np.abs(times_ms[idx[near_best]] - template_latency)
    peak_i = int(idx[near_best[np.argmin(distances)]])

    return float(oriented[peak_i]), float(times_ms[peak_i])
