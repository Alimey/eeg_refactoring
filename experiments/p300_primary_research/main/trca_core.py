"""
Core TRCA (Task-Related Component Analysis) math.

Fitting, trial projection, and forward-model (pattern) computation.
"""

import numpy as np
from scipy.linalg import eigh

from config import TRCA_REG, TRCA_FIT_TMIN, TRCA_FIT_TMAX


def trca_patterns(epochs_data, W):
    """Forward patterns by regression; returns (n_channels, n_components)."""
    X = np.asarray(epochs_data, dtype=float)
    n_trials, n_channels, _ = X.shape
    patterns = np.zeros((n_channels, W.shape[1]), dtype=float)

    for c in range(W.shape[1]):
        w = W[:, c]
        num = np.zeros(n_channels, dtype=float)
        den = 0.0
        for k in range(n_trials):
            Xk = X[k]
            yk = w @ Xk
            num += Xk @ yk
            den += float(yk @ yk)
        if den > 0:
            patterns[:, c] = num / den
    return patterns


def trca_fit(epochs_data, reg=TRCA_REG, n_components=None):
    """
    Fit TRCA: S w = lambda Q w.

    Uses S = (sum_i Xi)(sum_i Xi).T - Q, which is algebraically identical
    to sum_{i != j} Xi Xj.T but avoids the O(n_trials^2) loop.
    """
    X = np.asarray(epochs_data, dtype=float)
    if X.ndim != 3:
        raise ValueError("TRCA input must be (n_trials, n_channels, n_times)")

    n_trials, n_channels, _ = X.shape
    if n_trials < 2:
        raise ValueError("TRCA requires at least 2 trials")

    # Same centering convention as the previous TRCA script.
    Xc = X - X.mean(axis=2, keepdims=True)

    Q = np.einsum("tcn,tdn->cd", Xc, Xc, optimize=True)
    Xsum = Xc.sum(axis=0)
    S = Xsum @ Xsum.T - Q

    q_scale = np.trace(Q) / max(n_channels, 1)
    if not np.isfinite(q_scale) or q_scale <= 0:
        q_scale = 1.0
    Q_reg = Q + reg * q_scale * np.eye(n_channels)

    eigenvalues, eigenvectors = eigh(S, Q_reg)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.real(eigenvalues[order])
    W = np.real(eigenvectors[:, order])

    if n_components is None:
        n_components = n_channels
    n_components = min(int(n_components), n_channels)

    W = W[:, :n_components]
    eigenvalues = eigenvalues[:n_components]

    # Fix arbitrary filter scale.
    norms = np.linalg.norm(W, axis=0)
    norms[norms == 0] = 1.0
    W = W / norms

    patterns = trca_patterns(X, W)

    # Fix arbitrary sign using the strongest forward-pattern sensor.
    for c in range(n_components):
        p = patterns[:, c]
        if np.allclose(p, 0):
            continue
        imax = int(np.argmax(np.abs(p)))
        if p[imax] < 0:
            W[:, c] *= -1
            patterns[:, c] *= -1

    return W, eigenvalues, patterns


def trca_project_trials(epochs_data, W):
    """Project to shape (n_trials, n_components, n_times)."""
    X = np.asarray(epochs_data, dtype=float)
    return np.einsum("kc,tkn->tcn", W, X, optimize=True)


def get_trca_fit_data(epochs_obj):
    mask = (
        (epochs_obj.times >= TRCA_FIT_TMIN)
        & (epochs_obj.times <= TRCA_FIT_TMAX)
    )
    if not np.any(mask):
        raise RuntimeError(
            "TRCA fit window does not overlap the epoch time interval"
        )
    return epochs_obj.get_data()[:, :, mask]
