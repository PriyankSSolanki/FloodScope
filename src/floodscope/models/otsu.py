"""Training-fitted, one-dimensional Otsu thresholds for tabular SAR samples."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import f1_score


@dataclass(frozen=True, slots=True)
class OtsuModel:
    polarization: str
    threshold: float
    direction: str
    training_direction_f1: float
    bins: int


def otsu_threshold(values, bins: int = 256) -> float:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        raise ValueError("Otsu threshold requires at least one finite training value")
    if bins < 2:
        raise ValueError("Otsu histogram needs at least two bins")
    if np.min(data) == np.max(data):
        return float(data[0])
    histogram, edges = np.histogram(data, bins=bins)
    probability = histogram.astype(float) / histogram.sum()
    centers = (edges[:-1] + edges[1:]) / 2.0
    cumulative_weight = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * centers)
    global_mean = cumulative_mean[-1]
    denominator = cumulative_weight * (1.0 - cumulative_weight)
    between_class_variance = np.zeros_like(denominator)
    valid = denominator > 0
    between_class_variance[valid] = (
        (global_mean * cumulative_weight[valid] - cumulative_mean[valid]) ** 2 / denominator[valid]
    )
    return float(edges[int(np.argmax(between_class_variance)) + 1])


def predict_otsu(values, model: OtsuModel) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if model.direction == "less":
        return (data < model.threshold).astype(np.uint8)
    if model.direction == "greater":
        return (data > model.threshold).astype(np.uint8)
    raise ValueError(f"unsupported Otsu direction: {model.direction}")


def fit_otsu_model(values, labels, polarization: str, bins: int = 256) -> OtsuModel:
    """Fit threshold on training values and choose direction on training labels."""

    data = np.asarray(values, dtype=float)
    target = np.asarray(labels, dtype=int)
    valid = np.isfinite(data)
    if not valid.any():
        raise ValueError("Otsu fit has no finite values")
    data, target = data[valid], target[valid]
    if not np.isin(target, [0, 1]).all():
        raise ValueError("Otsu labels must be binary 0/1")
    threshold = otsu_threshold(data, bins=bins)
    candidates = []
    for direction in ("less", "greater"):
        prediction = predict_otsu(data, OtsuModel(polarization, threshold, direction, 0.0, bins))
        score = float(f1_score(target, prediction, zero_division=0))
        candidates.append((score, direction))
    score, direction = max(candidates, key=lambda item: (item[0], item[1] == "less"))
    return OtsuModel(polarization, threshold, direction, score, bins)


def model_to_dict(model: OtsuModel) -> dict:
    return asdict(model)
