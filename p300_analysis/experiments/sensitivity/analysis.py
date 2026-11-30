"""SNR повторных блоков и сравнение контрастов внутри записи."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from cam16 import distances, xyz_to_cam16_ucs
from config import CONTRASTS, DIRECTIONS


NOISE_WINDOW_S = (-0.200, 0.0)
DE_DECIMALS = 6
DEFAULT_BLOCK_EPOCHS = 10
DEFAULT_SEED = 20261026
N_RESAMPLES = 99_999
SAMPLE_COLUMNS = ["direction", "nominal_dE", "protocol_block", "block_start_json_index",
                  "actual_dE", "n_available_epochs", "n_epochs", "snr_linear"]


def presentation_blocks(records):
    """Размечает Test до фильтрации ЭЭГ, включая журналы без поля epoch."""
    blocks = {}
    explicit_starts = {}
    previous = None
    for index, event in enumerate(records):
        if event.get("type") in ("input_start", "input_end"):
            previous = None
        if event.get("type") != "Test":
            continue
        protocol_epoch = event.get("epoch")
        block = event.get("block")
        if protocol_epoch is not None:
            start = explicit_starts.setdefault((block, protocol_epoch), index)
            previous = None
        else:
            key = block, event.get("direction"), event.get("dE")
            if key != previous:
                start = index
                previous = key
        blocks[index] = (protocol_epoch, start)
    return blocks


def epoch_blocks(metadata, records):
    """Находит блок и ΔE пары Reference–Test для каждой сохранённой эпохи."""
    rows = metadata[["direction", "dE", "transition", "test_json_index"]].reset_index(drop=True)
    rows = rows.rename(columns={"dE": "nominal_dE"})
    blocks = presentation_blocks(records)
    rows[["protocol_block", "block_start_json_index"]] = pd.DataFrame(
        [blocks[int(index)] for index in rows.test_json_index], columns=[0, 1],
    )
    offsets = {"to_test": -1, "to_reference": 1}
    epoch_pairs = [(int(index) + offsets[transition], int(index))
                   for index, transition in zip(rows.test_json_index, rows.transition)]
    pairs = list(dict.fromkeys(epoch_pairs))

    color_indices = sorted({index for pair in pairs for index in pair})
    if not color_indices:
        return rows.assign(actual_dE=np.nan)
    xyz = []
    for index in color_indices:
        try:
            if not 0 <= index < len(records):
                raise IndexError(index)
            xyz.append([float(records[index][key]) for key in ("X", "Y_tri", "Z")])
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"В timestamps.json у события {index} требуются X, Y_tri и Z") from error

    # Преобразуем каждый уникальный цвет один раз.
    unique, inverse = np.unique(xyz, axis=0, return_inverse=True)
    jab = xyz_to_cam16_ucs(unique)[inverse]
    by_index = dict(zip(color_indices, jab))
    references, tests = zip(*pairs)
    _, corrected = distances([by_index[i] for i in references], [by_index[i] for i in tests])
    by_pair = dict(zip(pairs, np.round(corrected, DE_DECIMALS)))
    return rows.assign(actual_dE=[by_pair[pair] for pair in epoch_pairs])


def snr_windows(times, signal_window):
    start, stop = signal_window
    noise_start, noise_stop = NOISE_WINDOW_S
    dt = times[1] - times[0]
    if not 0 <= start < stop or times[-1] < stop - dt / 2 or times[0] > noise_start + dt / 2:
        raise ValueError("Эпохи должны покрывать окна фона и ответа; проверьте SIGNAL_WINDOW_S")
    noise = (times >= noise_start - 1e-12) & (times < noise_stop)
    response = (times >= start) & (times <= stop)
    if not noise.any() or not response.any():
        raise ValueError("В окне фона или ответа нет отсчётов")
    return response, noise


def power_snr(erp, response, noise):
    noise_power = np.mean(erp[noise] ** 2)
    response_power = np.mean(erp[response] ** 2)
    ratio = response_power / noise_power if noise_power > 0 else np.nan
    return ratio if np.isfinite(ratio) else np.nan


def snr_samples(signals, times, blocks, signal_window, n_epochs, seed):
    """Усредняет одинаковое число эпох без возвращения в каждом блоке."""
    if not isinstance(n_epochs, int) or isinstance(n_epochs, bool) or n_epochs < 1:
        raise ValueError("N_EPOCHS_PER_BLOCK должен быть положительным целым числом")
    response, noise = snr_windows(times, signal_window)

    rows = []
    for block_start, group in blocks.groupby("block_start_json_index"):
        conditions = group[["direction", "nominal_dE"]].drop_duplicates()
        if len(conditions) != 1:
            raise ValueError(f"В блоке с событием {block_start} есть несколько цветовых условий")
        direction, nominal = conditions.iloc[0]
        if direction not in DIRECTIONS or nominal not in CONTRASTS:
            continue
        n_used = 0
        snr = np.nan
        if len(group) >= n_epochs:
            rng = np.random.default_rng([seed, int(block_start)])
            chosen = rng.choice(group.index.to_numpy(), n_epochs, replace=False)
            erp = signals[chosen].mean(axis=0)
            snr = power_snr(erp, response, noise)
            n_used = n_epochs
        rows.append((direction, nominal, group.protocol_block.iloc[0], block_start,
                     group.actual_dE.mean(), len(group), n_used, snr))
    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def mean_difference(a, b, axis):
    return a.mean(axis=axis) - b.mean(axis=axis)


def compare_conditions(samples, alpha, seed):
    """Двусторонний перестановочный тест для разности средних SNR по блокам."""
    if not 0 < alpha < 1:
        raise ValueError("ALPHA должен быть между 0 и 1")

    grouped = samples.groupby(["direction", "nominal_dE"])
    block_snr = {key: group.snr_linear.dropna().to_numpy() for key, group in grouped}
    conditions = grouped.agg(
        n_blocks=("block_start_json_index", "size"),
        n_valid_snr=("snr_linear", "count"),
        n_available_epochs=("n_available_epochs", "sum"),
        n_epochs=("n_epochs", "sum"),
        mean_actual_dE=("actual_dE", "mean"),
        mean_snr_linear=("snr_linear", "mean"),
        sd_snr_linear=("snr_linear", "std"),
    )
    conditions = conditions.reindex(pd.MultiIndex.from_product(
        [DIRECTIONS, CONTRASTS], names=["direction", "nominal_dE"],
    ))
    counts = ["n_blocks", "n_valid_snr", "n_available_epochs", "n_epochs"]
    conditions[counts] = conditions[counts].fillna(0).astype(int)

    rows = []
    rng = np.random.default_rng(seed)
    for direction, (first, second) in product(DIRECTIONS, combinations(CONTRASTS, 2)):
        a, b = conditions.loc[(direction, first)], conditions.loc[(direction, second)]
        p = np.nan
        if min(a.n_valid_snr, b.n_valid_snr) >= 2:
            p = permutation_test(
                (block_snr[(direction, first)], block_snr[(direction, second)]),
                mean_difference, permutation_type="independent", alternative="two-sided",
                n_resamples=N_RESAMPLES, batch=1024, random_state=rng,
            ).pvalue
        rows.append(dict(direction=direction, nominal_dE_a=first, nominal_dE_b=second,
                         n_a=int(a.n_valid_snr), n_b=int(b.n_valid_snr),
                         mean_snr_a=a.mean_snr_linear, mean_snr_b=b.mean_snr_linear,
                         mean_snr_difference=a.mean_snr_linear - b.mean_snr_linear,
                         p_raw=p, status="insufficient_blocks"))

    comparisons = pd.DataFrame(rows)
    comparisons["p_holm"] = holm_adjust(comparisons.p_raw)
    tested = comparisons.p_holm.notna()
    comparisons.loc[tested, "status"] = "not_significant"
    comparisons.loc[tested & (comparisons.p_holm < alpha), "status"] = "significant"
    return conditions.reset_index(), comparisons


def holm_adjust(p_values):
    """Поправка Холма для всей семьи запланированных сравнений."""
    ordered = p_values.dropna().sort_values()
    multipliers = len(p_values) - np.arange(len(ordered))
    adjusted = np.maximum.accumulate(ordered.to_numpy() * multipliers)
    return pd.Series(adjusted.clip(0, 1), index=ordered.index).reindex(p_values.index)
