"""Logistic regression baseline over engineered pairwise fingerprint features.

Evaluated before the graph model so the graph model's reported improvement
(if any) is measured against something real, per the project's evaluation
requirements -- not asserted without a comparison point.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def make_pair_features(features: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    fa = features[idx_a]
    fb = features[idx_b]
    return np.concatenate([fa * fb, np.abs(fa - fb)], axis=1)


def train_baseline(
    X_train: np.ndarray, y_train: np.ndarray, C: float = 1.0, max_iter: int = 2000, seed: int = 42
) -> LogisticRegression:
    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
    clf.fit(X_train, y_train)
    return clf
