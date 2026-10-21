"""Индивидуальные показатели VEP, групповой сбор и нормировка."""

import mne
import numpy as np
from data_loading import person_process
from contrasts import load_subject_contrasts
from xdawn import fit_xdawn
from peaks import detect_subject_peak_pair, make_adaptive_peak_windows, extract_local_peak
from config import (
    CONTRASTS,
    DATA_FOLDERS_DICT,
    DEFAULT_COMPONENT,
    DIRECTIONS,
    SUBJECTS,
    SUBJECT_COMPONENTS,
    SUBJECT_PEAK_WINDOW_OVERRIDES,
)


def collect_subject_results():
    subject_results = []

    peak_diagnostics = []

    topo_entries = []

    for center, person_idx in SUBJECTS:
        key = (center, person_idx)
        folder = DATA_FOLDERS_DICT[center][person_idx]
        comp_1based = SUBJECT_COMPONENTS.get(key, DEFAULT_COMPONENT)
        contrast_by_cell = load_subject_contrasts(center, folder)

        print(f"\n=== center {center} / {folder}: компонента {comp_1based} ===")

        all_epochs = person_process(center, folder)
        W_top, patterns = fit_xdawn(all_epochs)

        if not 1 <= comp_1based <= len(W_top):
            raise ValueError(f"Недоступная компонента xDAWN: {comp_1based}")
        comp_idx = comp_1based - 1
        times = all_epochs.times * 1000

        vchan = np.einsum('c,nct->nt', W_top[comp_idx], all_epochs.get_data())

        info_vc = mne.create_info(
            ch_names=[f"xDAWN_Comp_{comp_1based}"],
            sfreq=all_epochs.info["sfreq"],
            ch_types=["eeg"]
        )
        epochs_vc = mne.EpochsArray(
            data=vchan[:, np.newaxis, :],
            info=info_vc,
            tmin=all_epochs.tmin,
            metadata=all_epochs.metadata,
            verbose=False
        )

        # Знак и окна пиков определяются по среднему всех эпох человека.
        erp_uV = epochs_vc.average().data[0] * 1e6
        component_sign, p100_template, neg_template = detect_subject_peak_pair(erp_uV, times)
        p100_window, neg_window = make_adaptive_peak_windows(p100_template, neg_template)

        if key in SUBJECT_PEAK_WINDOW_OVERRIDES:
            override = SUBJECT_PEAK_WINDOW_OVERRIDES[key]
            p100_window = tuple(override.get("p100", p100_window))
            neg_window = tuple(override.get("neg", neg_window))

        print(f"  знак компоненты: {component_sign:+.0f}")
        print(f"  P100 template: {p100_template:.1f} мс, окно {p100_window[0]:.1f}-{p100_window[1]:.1f} мс")
        print(f"  NEG  template: {neg_template:.1f} мс, окно {neg_window[0]:.1f}-{neg_window[1]:.1f} мс")

        peak_diagnostics.append({
            "label": folder,
            "times": times.copy(),
            "erp": erp_uV * component_sign,
            "p100_template": p100_template,
            "neg_template": neg_template,
            "p100_window": p100_window,
            "neg_window": neg_window,
        })

        amp_by_cell, lat_by_cell = {}, {}
        neg_amp_by_cell, neg_lat_by_cell = {}, {}

        for d in DIRECTIONS:
            for c in CONTRASTS:
                sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
                if len(sub_epochs) == 0:
                    print(f"  нет эпох для ({d}, dE = {c})")
                    continue

                data_uV = sub_epochs.average().data[0] * 1e6

                p_amp, p_lat = extract_local_peak(
                    data_uV, times, p100_window, component_sign,
                    polarity=+1, template_latency=p100_template,
                )
                n_amp, n_lat = extract_local_peak(
                    data_uV, times, neg_window, component_sign,
                    polarity=-1, template_latency=neg_template,
                )

                amp_by_cell[(d, c)] = p_amp
                lat_by_cell[(d, c)] = p_lat
                neg_amp_by_cell[(d, c)] = n_amp
                neg_lat_by_cell[(d, c)] = n_lat

                if np.isnan(p_lat):
                    print(f"  [peak] нет локального P100 для ({d}, dE={c}) -> NaN")
                if np.isnan(n_lat):
                    print(f"  [peak] нет локального NEG после P100 для ({d}, dE={c}) -> NaN")

        subject_results.append({
            "label": folder,
            "center": center,
            "contrast": contrast_by_cell,
            "amp": amp_by_cell,
            "lat": lat_by_cell,
            "neg_amp": neg_amp_by_cell,
            "neg_lat": neg_lat_by_cell,
        })

        # Сигнал и паттерн компоненты имеют одинаковую ориентацию.
        topo_entries.append(
            (f"{folder} (comp {comp_1based})",
             patterns[comp_idx] * component_sign,
             all_epochs.info.copy())
        )

    return subject_results, peak_diagnostics, topo_entries


def normalize_amplitudes(subject_results, mode, verbose=True):
    """Раздельные положительные масштабы P100 и NEG; латентности неизменны."""
    if mode is None:
        return
    if mode not in ("group", "subject"):
        raise ValueError(f"Неизвестный режим нормировки: {mode}")
    groups = [subject_results] if mode == "group" else [[rec] for rec in subject_results]
    for group in groups:
        values = {
            field: [abs(v) for rec in group for v in rec[field].values() if np.isfinite(v)]
            for field in ("amp", "neg_amp")
        }
        if not all(values.values()):
            continue
        scales = {field: float(np.mean(v)) for field, v in values.items()}
        if any(scale == 0 for scale in scales.values()):
            raise ValueError("Нельзя нормировать амплитуды с нулевым масштабом")
        label = "group" if mode == "group" else group[0]["label"]
        if verbose:
            print(f"Нормировка {label}: P100 = {scales['amp']:.4f}, NEG = {scales['neg_amp']:.4f}")
        for rec in group:
            for field, scale in scales.items():
                rec[field] = {key: value / scale for key, value in rec[field].items()}


def subject_value(rec, field, d, c):
    """
    Возвращает показатель человека для направления и контраста.

    При d=None усредняет направления внутри человека.
    """
    if d is not None:
        return rec[field].get((d, c), np.nan)

    values = [
        rec[field][(dd, c)] for dd in DIRECTIONS
        if not np.isnan(rec[field].get((dd, c), np.nan))
    ]
    return float(np.mean(values)) if values else np.nan


def subject_contrast(rec, field, d, c):
    """dE для тех же условий, из которых получен показатель человека."""
    if d is not None:
        return rec["contrast"][(d, c)]
    values = [
        rec["contrast"][(dd, c)] for dd in DIRECTIONS
        if not np.isnan(rec[field].get((dd, c), np.nan))
    ]
    return float(np.mean(values)) if values else np.nan
