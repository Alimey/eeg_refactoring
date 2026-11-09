"""Поиск каналов по имени без учёта регистра и суффиксов референса."""

import warnings

import mne

REFERENCE_SUFFIXES = ("-A1A2", "-A1", "-A2", "-REF", "-Ref")


def base_name(name):
    name = str(name).strip()
    for suffix in REFERENCE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_channels(ch_names, wanted):
    """Имена из ch_names, совпадающие с wanted (в порядке wanted)."""
    lookup = {base_name(name).lower(): name for name in ch_names}
    return [lookup[name.lower()] for name in wanted if name.lower() in lookup]


def frontal_channels(ch_names, wanted):
    """Лобные каналы; если названных нет — два самых передних по схеме 10–20."""
    found = find_channels(ch_names, wanted)
    if found:
        return found
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        positions = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    positions = {key.lower(): value for key, value in positions.items()}
    known = [name for name in ch_names if base_name(name).lower() in positions]
    if not known:
        raise ValueError(f"Не найдены лобные каналы среди {list(ch_names)}. "
                         "Задайте FRONTAL_CHANNELS в settings.py.")
    known.sort(key=lambda name: -positions[base_name(name).lower()][1])
    return known[:2]
