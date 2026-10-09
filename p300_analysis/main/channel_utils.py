"""
Channel-name normalization and standard 10-20 montage handling.
"""

import mne

from config import MONTAGE_NAME, NORMALIZE_CHANNEL_NAMES


def normalize_eeg_channel_name(name):
    """
    Convert common acquisition/reference channel labels to MNE 10-20 names.

    Examples
    --------
    Oz-A1A2 -> Oz
    Cz-A1   -> Cz
    Po7     -> PO7
    Cp3     -> CP3
    Fc1     -> FC1
    """
    base = str(name)

    # Remove common reference suffixes.
    for suffix in ("-A1A2", "-A1", "-A2"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break

    # Normalize common MNE capitalization.
    prefix_map = {
        "Po": "PO",
        "Cp": "CP",
        "Fc": "FC",
        "Ft": "FT",
        "Tp": "TP",
        "Af": "AF",
    }

    for old, new in prefix_map.items():
        if base.startswith(old):
            base = new + base[len(old):]
            break

    return base


def apply_standard_montage(raw_obj):
    """
    Normalize channel names and attach a standard MNE montage.

    Returns
    -------
    montage : mne.channels.DigMontage
    montage_eeg_channels : list of str
        EEG channels from raw that have coordinates in the montage.
    """
    if NORMALIZE_CHANNEL_NAMES:
        rename_map = {}

        existing = set(raw_obj.ch_names)

        for old_name in raw_obj.ch_names:
            new_name = normalize_eeg_channel_name(old_name)

            if new_name == old_name:
                continue

            # Avoid accidental duplicate names.
            if new_name in existing and new_name != old_name:
                print(
                    f"WARNING: not renaming {old_name!r} -> {new_name!r} "
                    "because the target name already exists."
                )
                continue

            rename_map[old_name] = new_name
            existing.discard(old_name)
            existing.add(new_name)

        if rename_map:
            print("Renaming channels for standard montage:")
            for old_name, new_name in rename_map.items():
                print(f"  {old_name} -> {new_name}")

            raw_obj.rename_channels(rename_map)

    montage = mne.channels.make_standard_montage(MONTAGE_NAME)

    # Attach positions for all recognized standard channels.
    raw_obj.set_montage(
        montage,
        match_case=False,
        on_missing="ignore",
        verbose=False,
    )

    montage_names_lower = {
        ch.lower(): ch
        for ch in montage.ch_names
    }

    eeg_picks = mne.pick_types(
        raw_obj.info,
        eeg=True,
        meg=False,
        exclude=[],
    )

    montage_eeg_channels = [
        raw_obj.ch_names[p]
        for p in eeg_picks
        if raw_obj.ch_names[p].lower() in montage_names_lower
    ]

    print()
    print(f"Standard montage applied: {MONTAGE_NAME}")
    print(
        f"EEG channels with montage coordinates: "
        f"{len(montage_eeg_channels)}"
    )

    unmatched_eeg = [
        raw_obj.ch_names[p]
        for p in eeg_picks
        if raw_obj.ch_names[p].lower() not in montage_names_lower
    ]

    if unmatched_eeg:
        print(
            "EEG-like channels excluded from TRCA topography because "
            "they have no standard montage coordinate:"
        )
        print("  " + ", ".join(unmatched_eeg))

    if len(montage_eeg_channels) < 2:
        raise RuntimeError(
            "Too few EEG channels matched the standard montage. "
            "Check channel names / NORMALIZE_CHANNEL_NAMES."
        )

    return montage, montage_eeg_channels


def resolve_channel_name(raw_obj, requested_name):
    """
    Resolve channel name exactly first, then case-insensitively.
    """
    if requested_name in raw_obj.ch_names:
        return requested_name

    lower_map = {
        ch.lower(): ch
        for ch in raw_obj.ch_names
    }

    if requested_name.lower() in lower_map:
        return lower_map[requested_name.lower()]

    raise RuntimeError(
        f"Channel {requested_name!r} was not found in the BDF. "
        f"Available channels include: {raw_obj.ch_names}"
    )
