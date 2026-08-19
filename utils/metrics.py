"""Custom metric utilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
import config as cfg


def per_class_f1(y_true, y_pred, labels=None) -> pd.Series:
    """F1-score per class (macro-averaged for each label)."""
    labels = labels or cfg.GENRES
    scores = f1_score(y_true, y_pred, labels=labels, average=None)
    return pd.Series(scores, index=labels)


def normalized_confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Row-normalised confusion matrix (each row sums to 1)."""
    labels = labels or cfg.GENRES
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)


def genre_similarity(X, y, labels=None) -> pd.DataFrame:
    """Compute inter-genre cosine similarity from mean feature vectors.

    Returns a symmetric DataFrame indexed/columned by genre labels.
    """
    labels = labels or cfg.GENRES
    means = pd.DataFrame(X).groupby(y).mean()
    # cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(means)
    return pd.DataFrame(sim, index=means.index, columns=means.index)
