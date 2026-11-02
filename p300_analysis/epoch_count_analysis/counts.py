"""Число эпох после загрузки и сопоставления меток, включая пустые условия."""

import pandas as pd
from analysis_scope import transition_mode

from config import CONTRASTS, DIRECTIONS
from epoch_count_analysis.sampling import EPOCH_POLICY, requested_grid


def epoch_counts(epochs, center, recording, settings):
    metadata = epochs.metadata
    unmatched = metadata.direction.isna() | metadata.dE.isna()
    valid = metadata.direction.isin(DIRECTIONS) & metadata.dE.isin(CONTRASTS)
    counts = metadata.loc[valid].groupby(["direction", "dE"]).size()
    rows = []
    for direction in DIRECTIONS:
        for nominal in CONTRASTS:
            available = int(counts.get((direction, nominal), 0))
            rows.append({"center": center, "recording": recording, "direction": direction,
                         "dE_nominal": nominal, "available_epochs": available,
                         "max_requested_n": max((n for n in settings.n_values if n <= available), default=0),
                         "requested_n": ";".join(map(str, settings.n_values)),
                         "epochs_in_recording": len(epochs),
                         "unmatched_epochs_in_recording": int(unmatched.sum()),
                         "other_condition_epochs_in_recording": int((~valid & ~unmatched).sum()),
                         "mne_dropped_epochs_in_recording": len(epochs.drop_log) - len(epochs)})
    return pd.DataFrame(rows).assign(transition_mode=transition_mode())


def epoch_usage(records, settings, ns=None):
    if ns is None:
        ns = requested_grid([count for record in records
                             for count in record['available_epochs'].values()], settings)
    rows = []
    for record in records:
        for (direction, nominal), available in record['available_epochs'].items():
            for n in ns:
                rows.append({'center': record['center'], 'recording': record['recording'],
                             'direction': direction, 'dE_nominal': nominal, 'n': n,
                             'available_epochs': available, 'used_epochs': min(n, available),
                             'capped': available < n, 'epoch_policy': EPOCH_POLICY})
    return pd.DataFrame(rows).assign(transition_mode=transition_mode())
