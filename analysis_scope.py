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


def configure_experiment(subjects=None, transition=None):
    """
    Испытуемые и режим переходов отдельного исследования.

    None — взять значение из config.py основного анализа. Режим переходов
    устанавливается для всего процесса, поэтому вызывайте функцию один раз
    в начале main() исследования. Возвращает список испытуемых.
    """
    if transition is not None:
        config.EPOCH_TRANSITION = transition_mode(transition)
    subjects = [tuple(item) for item in (config.SUBJECTS if subjects is None else subjects)]
    if not subjects:
        raise ValueError("Не выбраны испытуемые")
    for center, index in subjects:
        recordings = config.DATA_FOLDERS_DICT.get(center, [])
        if not 0 <= index < len(recordings):
            raise ValueError(f"Нет записи с индексом {index} у центра {center} в DATA_FOLDERS_DICT")
    print(f"Испытуемые: {subjects}; режим переходов: {transition_mode()}", flush=True)
    return subjects


def selected_transitions(mode=None):
    mode = transition_mode(mode)
    return ("to_test", "to_reference") if mode == "both" else (mode,)


def transition_title():
    return TRANSITION_TITLES[transition_mode()]


def result_directory(root, center):
    center_folder = f"{center}_center" if isinstance(center, int) else center
    return Path(root) / center_folder / transition_mode()
