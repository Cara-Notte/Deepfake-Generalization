"""Ranking and thresholded metrics. Real is class 0 and fake is class 1."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def calculate_metrics(labels, scores, threshold=0.5):
    labels, scores = np.asarray(labels), np.asarray(scores)
    predicted = (scores >= threshold).astype(int)
    real, fake = labels == 0, labels == 1
    return {
        "n": int(len(labels)),
        "auc": float(roc_auc_score(labels, scores)) if real.any() and fake.any() else None,
        "accuracy": float((predicted == labels).mean()),
        "fake_recall": float((predicted[fake] == 1).mean()) if fake.any() else None,
        "real_recall": float((predicted[real] == 0).mean()) if real.any() else None,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }
