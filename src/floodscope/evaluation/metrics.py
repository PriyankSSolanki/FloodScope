"""Pixel-sample classification metrics and inference timing."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, jaccard_score


def evaluate_predictions(y_true, y_pred) -> dict[str, object]:
    truth = np.asarray(y_true, dtype=int)
    prediction = np.asarray(y_pred, dtype=int)
    if truth.shape != prediction.shape:
        raise ValueError("truth and prediction arrays must have the same shape")
    if not np.isin(truth, [0, 1]).all() or not np.isin(prediction, [0, 1]).all():
        raise ValueError("truth and prediction arrays must contain only labels 0 and 1")
    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    return {
        "row_count": int(truth.size),
        "accuracy": float(accuracy_score(truth, prediction)),
        "water": {
            "iou": float(jaccard_score(truth, prediction, pos_label=1, zero_division=0)),
            "f1": float(f1_score(truth, prediction, pos_label=1, zero_division=0)),
            "precision": float(precision_score(truth, prediction, pos_label=1, zero_division=0)),
            "recall": float(recall_score(truth, prediction, pos_label=1, zero_division=0)),
        },
        "background": {
            "iou": float(jaccard_score(truth, prediction, pos_label=0, zero_division=0)),
            "f1": float(f1_score(truth, prediction, pos_label=0, zero_division=0)),
            "precision": float(precision_score(truth, prediction, pos_label=0, zero_division=0)),
            "recall": float(recall_score(truth, prediction, pos_label=0, zero_division=0)),
        },
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, prediction, average="weighted", zero_division=0)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
    }


def timed_predict(model, features) -> tuple[np.ndarray, float]:
    start = perf_counter()
    result = model.predict(features)
    elapsed = perf_counter() - start
    return np.asarray(result), elapsed
