"""Binary temperature scaling on held-out logits and scoring utilities."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import precision_recall_curve


def probabilities(logits, temperature=1.0):
    return expit(np.asarray(logits, dtype=float) / temperature)


def fit_temperature(logits, labels):
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        raise ValueError("Temperature fitting requires both classes")

    def loss(log_temperature):
        z = logits / np.exp(log_temperature)
        return np.mean(np.logaddexp(0, z) - labels * z)

    result = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return float(np.exp(result.x))


def f1_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, np.finfo(float).eps)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def reliability(labels, scores, bins=10):
    labels, scores = np.asarray(labels), np.asarray(scores)
    indices = np.minimum((scores * bins).astype(int), bins - 1)
    result = []
    for index in range(bins):
        mask = indices == index
        if mask.any():
            result.append({
                "low": index / bins,
                "high": (index + 1) / bins,
                "n": int(mask.sum()),
                "avg_score": float(scores[mask].mean()),
                "positive_rate": float(labels[mask].mean()),
            })
    return result
