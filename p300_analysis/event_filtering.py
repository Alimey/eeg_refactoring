"""Структурная очистка событий JSON."""

import numpy as np

STIM_TYPES = ("Reference", "Test")
INPUT_TYPES = ("input_start", "input_end")

REMOVE_SECOND_REF_IN_TRUE_REF_REF = True
REMOVE_FIRST_STIM_AFTER_INPUT_END = True
REMOVE_UNPAIRED_REFERENCES = True


def filter_bad_json_events(json_all):
    """
    Восстанавливает метки Reference и удаляет структурно неверные стимулы.

    Возвращает очищенные события и маску относительно исходного списка стимулов.
    """
    # Поиск пар Reference → Test
    paired_test_for_reference = {}
    pending_references = []

    for original_idx, event in enumerate(json_all):
        event_type = event.get("type")

        if event_type in INPUT_TYPES:
            pending_references = []
            continue

        if event_type == "Reference":
            pending_references.append(original_idx)
            continue

        if event_type == "Test":
            for ref_idx in pending_references:
                paired_test_for_reference[ref_idx] = original_idx
            pending_references = []

    # Reference получает dE и direction парного Test.
    json_labeled = [dict(event) for event in json_all]
    for ref_idx, test_idx in paired_test_for_reference.items():
        test_event = json_all[test_idx]
        json_labeled[ref_idx]["dE"] = test_event.get("dE")
        json_labeled[ref_idx]["direction"] = test_event.get("direction")

    stim_records = [
        (idx, event)
        for idx, event in enumerate(json_labeled)
        if event.get("type") in STIM_TYPES
    ]

    all_reference_indices = [
        i for i, event in enumerate(json_all) if event.get("type") == "Reference"
    ]
    unpaired_reference_indices = {
        i for i in all_reference_indices if i not in paired_test_for_reference
    }

    bad_indices = set()

    # Второй Reference в последовательности Reference → Reference
    if REMOVE_SECOND_REF_IN_TRUE_REF_REF:
        for i in range(1, len(json_all)):
            if (
                json_all[i - 1].get("type") == "Reference"
                and json_all[i].get("type") == "Reference"
            ):
                bad_indices.add(i)

    # Первый стимул после input_end
    if REMOVE_FIRST_STIM_AFTER_INPUT_END:
        waiting_for_stim = False
        for i, event in enumerate(json_all):
            event_type = event.get("type")
            if event_type == "input_end":
                waiting_for_stim = True
                continue
            if waiting_for_stim and event_type in STIM_TYPES:
                bad_indices.add(i)
                waiting_for_stim = False

    # Непарные Reference
    if REMOVE_UNPAIRED_REFERENCES:
        bad_indices.update(unpaired_reference_indices)

    keep_mask = np.array(
        [orig_idx not in bad_indices for orig_idx, _ in stim_records], dtype=bool
    )
    filtered_json = [rec[1] for i, rec in enumerate(stim_records) if keep_mask[i]]

    return filtered_json, keep_mask