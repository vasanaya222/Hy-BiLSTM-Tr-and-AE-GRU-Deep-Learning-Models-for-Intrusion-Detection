
# Non-Negative Matrix Factorization (NMF) 

import numpy as np
import pandas as pd

def itakura_saito_divergence(V, WH):

    eps = np.finfo(float).eps
    WH_safe = np.maximum(WH, eps)
    ratio = np.maximum(V / WH_safe, eps)
    return np.sum(ratio - np.log(ratio) - 1)

def nmf_feature_extraction(X, y, max_iter=100, tol=1e-6, rank=128, random_state=None):
    
    if isinstance(X, pd.DataFrame):
        X = X.values
    elif not isinstance(X, np.ndarray):
        raise TypeError("Input X must be a NumPy array or pandas DataFrame.")

    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 2, "Input X must be a 2D array (samples, features)"

    V = X.T

    if random_state is not None:
        np.random.seed(random_state)

    F, N = V.shape
    W = np.abs(np.random.randn(F, rank)) * np.mean(V) / rank
    H = np.abs(np.random.randn(rank, N)) * np.mean(V) / rank

    losses = []
    prev_loss = np.inf
    eps = np.finfo(float).eps

    for iteration in range(max_iter):
        WH = W @ H
        WH_safe = np.maximum(WH, eps)

        numerator_H = W.T @ (V / (WH_safe ** 2))
        denominator_H = W.T @ (1 / WH_safe)
        H *= numerator_H / np.maximum(denominator_H, eps)

        WH = W @ H
        WH_safe = np.maximum(WH, eps)
        numerator_W = (V / (WH_safe ** 2)) @ H.T
        denominator_W = (1 / WH_safe) @ H.T
        W *= numerator_W / np.maximum(denominator_W, eps)

        current_loss = itakura_saito_divergence(V, W @ H)
        losses.append(current_loss)

        if abs(prev_loss - current_loss) < tol:
            break
        prev_loss = current_loss

    extracted_features = H.T  
    return extracted_features, y, losses
