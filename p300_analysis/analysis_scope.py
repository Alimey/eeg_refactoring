"""Режим переходов и отдельные каталоги результатов каждого режима."""

from pathlib import Path
import config


TRANSITION_TITLES = {
    "both": "Reference ↔ Test",
    "to_test": "Reference → Test",
    "to_reference": "Test → Reference",
}


def transition_mode(mode=None):
    mode = config.EPOCH_TRANSITION if mode is None else mode
    if mode not in TRANSITION_TITLES:
        raise ValueError(f"Неизвестный EPOCH_TRANSITION={mode!r}; допустимы {tuple(TRANSITION_TITLES)}")
    return mode


def selected_transitions(mode=None):
    mode = transition_mode(mode)
    return ("to_test", "to_reference") if mode == "both" else (mode,)


def transition_title():
    return TRANSITION_TITLES[transition_mode()]


def result_directory(root, center):
    center_folder = f"{center}_center" if isinstance(center, int) else center
    return Path(root) / center_folder / transition_mode()
