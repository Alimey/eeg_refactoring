"""Метки фактических соседних переходов и структурная очистка JSON."""

import numpy as np

STIM_TYPES = ("Reference", "Test")
REMOVE_FIRST_STIM_AFTER_INPUT_END = True


def label_transition(records, index):
    """Условие Test, к которому или от которого произошёл данный переход."""
    event = records[index]
    previous = records[index - 1] if index > 0 else {}
    pair = previous.get("type"), event.get("type")
    if pair == ("Reference", "Test"):
        test_index, transition = index, "to_test"
    elif pair == ("Test", "Reference"):
        test_index, transition = index - 1, "to_reference"
    else:
        return None
    test = records[test_index]
    if test.get("direction") is None or test.get("dE") is None:
        return None
    return dict(event, direction=test["direction"], dE=test["dE"],
                transition=transition, test_json_index=test_index)


def filter_bad_json_events(json_all):
    """Маска относится ко всем исходным стимулам, до любого удаления событий."""
    filtered, keep = [], []
    waiting_after_input = False
    for index, event in enumerate(json_all):
        if event.get("type") == "input_end":
            waiting_after_input = True
        if event.get("type") not in STIM_TYPES:
            continue
        labeled = label_transition(json_all, index)
        valid = labeled is not None and not (REMOVE_FIRST_STIM_AFTER_INPUT_END and waiting_after_input)
        waiting_after_input = False
        keep.append(valid)
        if valid:
            filtered.append(labeled)
    return filtered, np.asarray(keep, dtype=bool)
