"""Общая сетка N и выбор min(N, доступно) эпох без возвращения."""

import hashlib

import numpy as np

EPOCH_POLICY = 'cap_at_available_v1'


def requested_grid(available, settings):
    maximum = min(max(available, default=0), max(settings.n_values))
    if maximum <= 0:
        return []
    return sorted({n for n in settings.n_values if n <= maximum} | {maximum})


def condition_rng(center, recording, direction, nominal, settings):
    digest = hashlib.sha256(f'{center}/{recording}/{direction}/{nominal:g}'.encode()).digest()
    seed = np.random.SeedSequence([settings.seed, *np.frombuffer(digest[:16], dtype='<u4').tolist()])
    return np.random.default_rng(seed)


def sample_averages(signals, ns, settings, rng):
    if not ns or not len(signals):
        return
    partial = [n for n in ns if n < len(signals)]
    if partial:
        order = np.array([rng.permutation(len(signals))[:max(partial)] for _ in range(settings.repeats)])
        sums = signals[order]
        np.cumsum(sums, axis=1, out=sums)
    full = np.broadcast_to(signals.mean(axis=0), (settings.repeats, signals.shape[1]))
    for n in ns:
        yield n, sums[:, n - 1] / n if n < len(signals) else full
