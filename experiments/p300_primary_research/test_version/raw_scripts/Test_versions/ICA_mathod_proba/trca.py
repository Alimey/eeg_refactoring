import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import CCA
from scipy.signal import welch

import pickle
import json


#######################
# Старый код для TRCA #
#######################

def trca_fit(epochs_data):
    """
    Fit TRCA spatial filters.
    Input:
      epochs_data: ndarray, shape (n_trials, n_channels, n_times)
    Returns:
      W: ndarray (n_channels, n_components) spatial filters (columns are filters)
      eigenvals: ndarray (n_components,) eigenvalues sorted descending
      S, Q: matrices used in TRCA (for reference)
    Notes:
      - We compute S = sum_{i != j} X_i X_j^T (inter-trial covariance)
      - Q = sum_k X_k X_k^T (sum of within-trial covariance)
      - Solve generalized eigenproblem S w = lambda Q w by computing pinv(Q) @ S
    """
    X = epochs_data  # alias
    n_trials, n_chan, n_times = X.shape

    # Center each trial in time (remove temporal mean per channel/trial)
    Xc = X - X.mean(axis=2, keepdims=True)

    # Compute S = sum_{i != j} X_i X_j^T
    S = np.zeros((n_chan, n_chan))
    for i in range(n_trials):
        Xi = Xc[i]
        for j in range(i + 1, n_trials):
            Xj = Xc[j]
            S += Xi @ Xj.T + Xj @ Xi.T  # add both symmetric parts

    # Compute Q = sum_k X_k X_k^T
    Q = np.zeros((n_chan, n_chan))
    for k in range(n_trials):
        Xk = Xc[k]
        Q += Xk @ Xk.T

    # Regularize Q slightly to avoid singularity
    reg = 1e-6 * np.trace(Q) / n_chan
    Q_reg = Q + reg * np.eye(n_chan)

    # Solve generalized eigenproblem by eigen-decomposition of pinv(Q) @ S
    # This gives columns of W as eigenvectors
    try:
        # prefer np.linalg.eig (general approach)
        M = np.linalg.pinv(Q_reg) @ S
        eigenvals, eigenvecs = np.linalg.eig(M)
    except np.linalg.LinAlgError:
        raise RuntimeError("Eigen decomposition failed. Check input data / regularization.")

    # Sort eigenvectors by descending eigenvalue (real parts)
    idx = np.argsort(np.real(eigenvals))[::-1]
    eigenvals = np.real(eigenvals[idx])
    eigenvecs = np.real(eigenvecs[:, idx])

    W = eigenvecs  # columns are spatial filters
    return W, eigenvals, S, Q_reg


def trca_patterns(epochs_data, W):
    """
    Estimate forward patterns for each TRCA component (sensor space maps).
    Using the regression formula: a = sum_k X_k y_k^T / sum_k y_k y_k^T,
    where y_k = w^T X_k is component time series for trial k.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components) spatial filters
    Returns:
      patterns: (n_chan, n_components) forward patterns (maps)
    """
    X = epochs_data
    n_trials, n_chan, n_times = X.shape
    n_components = W.shape[1]
    patterns = np.zeros((n_chan, n_components))

    for c in range(n_components):
        w = W[:, c:c+1]  # (n_chan, 1)
        num = np.zeros((n_chan, 1))
        den = 0.0
        for k in range(n_trials):
            Xk = X[k]  # (n_chan, n_times)
            yk = (w.T @ Xk)[0]  # (n_times,)
            num += (Xk @ yk[:, None])  # (n_chan, 1) accumulate Xk * yk
            den += (yk @ yk)  # scalar
        if den == 0:
            patterns[:, c] = 0.0
        else:
            a = (num / den).ravel()
            patterns[:, c] = a
    return patterns

def trca_project_trials(epochs_data, W):
    """
    Project raw trials using TRCA filters.
    Input:
      epochs_data: (n_trials, n_chan, n_times)
      W: (n_chan, n_components)
    Returns:
      proj: (n_components, n_trials, n_times) projected time series
    """
    X = epochs_data
    n_trials = X.shape[0]
    n_components = W.shape[1]
    n_times = X.shape[2]
    proj = np.zeros((n_components, n_trials, n_times))
    for k in range(n_trials):
        proj[:, k, :] = W.T @ X[k]
    return proj
