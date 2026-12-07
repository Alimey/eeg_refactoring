"""Единый xDAWN для всех стимулов человека в раннем временном окне."""

import mne
from mne.preprocessing import Xdawn
from config import (
    N_COMPONENTS,
    XDAWN_TRAIN_END,
    XDAWN_TRAIN_START,
)


def fit_xdawn(all_epochs, reg=None):
    """Обучает xDAWN на всех эпохах в заданном окне без разделения по контрастам."""
    train_epochs = all_epochs.copy().crop(
        tmin=XDAWN_TRAIN_START / 1000.0,
        tmax=XDAWN_TRAIN_END / 1000.0
    )

    xdawn_events = train_epochs.events.copy()
    xdawn_events[:, 2] = 1

    train_epochs_xdawn = mne.EpochsArray(
        data=train_epochs.get_data(),
        info=train_epochs.info,
        events=xdawn_events,
        event_id={"stim": 1},
        tmin=train_epochs.tmin,
        verbose=False,
    )

    xd = Xdawn(n_components=N_COMPONENTS, correct_overlap=False, reg=reg)
    xd.fit(train_epochs_xdawn)

    return xd.filters_["stim"][:N_COMPONENTS], xd.patterns_["stim"][:N_COMPONENTS]
