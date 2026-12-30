"""Random Forest model selection and persistence for the grouped benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


@dataclass(frozen=True, slots=True)
class TunedForest:
    model: RandomForestClassifier
    parameters: dict[str, Any]
    validation_f1: float


def tune_random_forest(
    x_train,
    y_train,
    x_validation,
    y_validation,
    *,
    parameter_grid: list[dict[str, Any]],
    random_seed: int,
    class_weight: str = "balanced_subsample",
    n_jobs: int = -1,
) -> TunedForest:
    if not parameter_grid:
        raise ValueError("parameter_grid must contain at least one parameter set")
    best: TunedForest | None = None
    for parameters in parameter_grid:
        model = RandomForestClassifier(
            **parameters,
            class_weight=class_weight,
            random_state=random_seed,
            n_jobs=n_jobs,
        )
        model.fit(x_train, y_train)
        prediction = model.predict(x_validation)
        score = float(f1_score(y_validation, prediction, zero_division=0))
        candidate = TunedForest(model=model, parameters=dict(parameters), validation_f1=score)
        if best is None or (candidate.validation_f1, -len(candidate.parameters)) > (best.validation_f1, -len(best.parameters)):
            best = candidate
    assert best is not None
    return best


def save_model(model: RandomForestClassifier, path: str) -> None:
    joblib.dump(model, path)


def load_model(path: str) -> RandomForestClassifier:
    loaded = joblib.load(path)
    if not isinstance(loaded, RandomForestClassifier):
        raise TypeError(f"saved object at {path} is not a RandomForestClassifier")
    return loaded
