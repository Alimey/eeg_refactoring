"""Small generic helper functions shared across the pipeline."""


def banner(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def safe_direction(direction):
    """Make a clean string for event names."""
    if direction is None:
        return "unknown"
    return str(direction)


def sanitize_for_filename(value):
    return (
        str(value)
        .replace("+", "plus")
        .replace("-", "minus")
        .replace("/", "_")
        .replace(" ", "_")
    )


def resolve_direction_order(metadata):
    """
    Sort directions using a preferred canonical order, appending any
    unexpected labels alphabetically afterward.

    Returns
    -------
    directions : list of str
    all_dE : list of int
    """
    preferred_direction_order = ["+a", "+b", "-a", "-b"]
    available_directions = set(
        metadata["direction"].dropna().astype(str).unique()
    )

    directions = [
        d for d in preferred_direction_order
        if d in available_directions
    ]
    # Include any unexpected labels too.
    directions += sorted(available_directions - set(directions))

    all_dE = sorted(
        metadata["dE"].dropna().astype(int).unique()
    )

    return directions, all_dE
