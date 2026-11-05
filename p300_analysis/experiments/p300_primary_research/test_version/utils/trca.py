import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import CCA
from scipy.signal import welch

import pickle
import json


def trca_fit(epochs_data):
    """
    Fit TRCA spatial filters (vectorized, same logic as original).
    """
    X = epochs_data
    n_trials, n_chan, n_times = X.shape

    # Center each trial in time
    Xc = X - X.mean(axis=2, keepdims=True)

    # Q = sum_k X_k X_k^T  (vectorized via einsum, replaces the k-loop)
    Q = np.einsum('kct,kdt->cd', Xc, Xc)

    # S = sum_{i != j} X_i X_j^T = Xsum @ Xsum^T - Q
    # (algebraic identity: sum over ALL ordered pairs i,j of Xi@Xj^T
    #  equals Xsum@Xsum^T; subtracting the i==j terms (=Q) leaves i!=j)
    Xsum = Xc.sum(axis=0)  # (n_chan, n_times)
    S = Xsum @ Xsum.T - Q

    # Regularize Q slightly to avoid singularity
    reg = 1e-6 * np.trace(Q) / n_chan
    Q_reg = Q + reg * np.eye(n_chan)

    try:
        M = np.linalg.pinv(Q_reg) @ S
        eigenvals, eigenvecs = np.linalg.eig(M)
    except np.linalg.LinAlgError:
        raise RuntimeError("Eigen decomposition failed. Check input data / regularization.")

    idx = np.argsort(np.real(eigenvals))[::-1]
    eigenvals = np.real(eigenvals[idx])
    eigenvecs = np.real(eigenvecs[:, idx])

    W = eigenvecs
    return W, eigenvals, S, Q_reg


def trca_patterns(epochs_data, W):
    """
    Estimate forward patterns for each TRCA component (vectorized).
    """
    X = epochs_data
    n_trials, n_chan, n_times = X.shape

    # y[c, k, t] = w_c . X_k[:, t]  for all components c at once
    Y = np.einsum('cn,knt->cnk' if False else 'nc,knt->ckt', W, X)  # see note below
    # num[c] = sum_k Xk @ y_{c,k}^T  -> shape (n_chan, n_components)
    num = np.einsum('knt,ckt->nc', X, Y)
    # den[c] = sum_k y_{c,k} . y_{c,k}
    den = np.einsum('ckt,ckt->c', Y, Y)

    patterns = np.zeros((n_chan, W.shape[1]))
    nonzero = den != 0
    patterns[:, nonzero] = num[:, nonzero] / den[nonzero]
    return patterns


def trca_project_trials(epochs_data, W):
    """
    Project raw trials using TRCA filters (vectorized).
    """
    # proj[c, k, t] = sum_n W[n, c] * X[k, n, t]
    proj = np.einsum('nc,knt->ckt', W, epochs_data)
    return proj