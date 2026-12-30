"""Run grouped Otsu and Random Forest experiments on the tabular samples."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from floodscope.data import load_dataset
from floodscope.evaluation.metrics import evaluate_predictions, timed_predict
from floodscope.evaluation.splits import split_samples
from floodscope.features import MODEL_A_FEATURES, MODEL_B_FEATURES, MODEL_C_FEATURES, build_feature_frame
from floodscope.models.otsu import fit_otsu_model, model_to_dict, predict_otsu
from floodscope.models.random_forest import save_model, tune_random_forest

LOGGER = logging.getLogger(__name__)


def _jsonable_config(config: dict) -> dict:
    """Return identifiers from the computed split without exposing row arrays."""
    return {
        "inhouse_event_split": config["inhouse_event_split"],
        "sen1_chip_split": config["sen1_chip_split"],
        "random_seed": config["random_seed"],
    }


def _metrics_by_group(frame: pd.DataFrame, truth: np.ndarray, predictions: dict[str, np.ndarray]) -> dict:
    result = {}
    group_key = frame["source"].astype(str) + ":" + frame.apply(
        lambda row: row["event_id"] if row["source"] == "InHouse_samples" else row["chip_id"], axis=1
    ).astype(str)
    for group_name, indices in group_key.groupby(group_key).groups.items():
        positions = np.asarray(list(indices), dtype=int)
        result[group_name] = {
            model_name: evaluate_predictions(truth[positions], prediction[positions])
            for model_name, prediction in predictions.items()
        }
    return result


def run_benchmark(root: Path, config_path: Path, output_root: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    bundle = load_dataset(root)
    split = split_samples(bundle.samples, config)
    frame = build_feature_frame(bundle.samples)
    train = frame.iloc[list(split.train_indices)].reset_index(drop=True)
    validation = frame.iloc[list(split.validation_indices)].reset_index(drop=True)
    test = frame.iloc[list(split.test_indices)].reset_index(drop=True)
    y_train = train["label"].to_numpy(dtype=int)
    y_validation = validation["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)

    output_root = output_root.expanduser().resolve()
    model_dir = output_root / "models"
    metric_dir = output_root / "metrics"
    prediction_dir = output_root / "predictions"
    for path in (model_dir, metric_dir, prediction_dir):
        path.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {
        "dataset_rows": bundle.profile.row_count,
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "group_assignments": split.group_assignments,
        "split_method": {
            "InHouse_samples": "held-out case_id events",
            "Sen1Flood11_samples": "held-out chip_id groups; country is not an event identifier in this sample",
        },
        "config": _jsonable_config(config),
        "validation": {},
        "test": {},
        "limitations": [
            "Sen1Flood11 country is USA for all observed rows, so those held-out groups are chip-level, not event-level or verified geographic separation.",
            "The tabular samples contain no coordinates or complete masks; metrics describe sampled pixels and cannot be mapped spatially.",
        ],
    }

    predictions: dict[str, np.ndarray] = {}
    validation_predictions: dict[str, np.ndarray] = {}
    otsu_models = {}
    for column, suffix in (("VV_db", "vv"), ("VH_db", "vh")):
        fitted = fit_otsu_model(train[column].to_numpy(), y_train, polarization=column)
        otsu_models[suffix] = fitted
        validation_predictions[f"Otsu_{suffix.upper()}"] = predict_otsu(validation[column].to_numpy(), fitted)
        start = perf_counter()
        predictions[f"Otsu_{suffix.upper()}"] = predict_otsu(test[column].to_numpy(), fitted)
        results["validation"][f"Otsu_{suffix.upper()}"] = {
            "metrics": evaluate_predictions(y_validation, validation_predictions[f"Otsu_{suffix.upper()}"]),
            "fitted_on": "training groups only",
        }
        results["test"][f"Otsu_{suffix.upper()}"] = {
            "metrics": evaluate_predictions(y_test, predictions[f"Otsu_{suffix.upper()}"]),
            "inference_seconds": perf_counter() - start,
            "model": model_to_dict(fitted),
        }

    forest_config = config["random_forest"]
    feature_sets = {
        "Model_A": MODEL_A_FEATURES,
        "Model_B": MODEL_B_FEATURES,
        "Model_C": MODEL_C_FEATURES,
    }
    selected_models = {}
    for name, feature_columns in feature_sets.items():
        tuned = tune_random_forest(
            train.loc[:, feature_columns].to_numpy(dtype=float),
            y_train,
            validation.loc[:, feature_columns].to_numpy(dtype=float),
            y_validation,
            parameter_grid=forest_config["parameter_grid"],
            random_seed=int(config["random_seed"]),
            class_weight=forest_config.get("class_weight", "balanced_subsample"),
            n_jobs=int(forest_config.get("n_jobs", -1)),
        )
        validation_pred = tuned.model.predict(validation.loc[:, feature_columns].to_numpy(dtype=float))
        validation_predictions[name] = validation_pred
        test_pred, elapsed = timed_predict(tuned.model, test.loc[:, feature_columns].to_numpy(dtype=float))
        predictions[name] = test_pred
        selected_models[name] = tuned.model
        model_path = model_dir / f"{name.lower()}.joblib"
        save_model(tuned.model, str(model_path))
        results["validation"][name] = {
            "metrics": evaluate_predictions(y_validation, validation_pred),
            "selected_parameters": tuned.parameters,
            "selected_on": "validation water-class F1",
        }
        results["test"][name] = {
            "metrics": evaluate_predictions(y_test, test_pred),
            "inference_seconds": elapsed,
            "selected_parameters": tuned.parameters,
            "features": list(feature_columns),
            "feature_importances": {
                column: float(value) for column, value in zip(feature_columns, tuned.model.feature_importances_)
            },
            "model_path": str(model_path.relative_to(output_root)).replace("\\", "/"),
        }

    results["test_by_group"] = _metrics_by_group(test, y_test, predictions)
    results["water_prediction_confidence"] = {
        name: {
            "min": float(np.min(model.predict_proba(test.loc[:, feature_sets[name]].to_numpy(dtype=float))[:, 1])),
            "median": float(np.median(model.predict_proba(test.loc[:, feature_sets[name]].to_numpy(dtype=float))[:, 1])),
            "max": float(np.max(model.predict_proba(test.loc[:, feature_sets[name]].to_numpy(dtype=float))[:, 1])),
        }
        for name, model in selected_models.items()
    }
    result_path = metric_dir / "benchmark.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    prediction_columns = [
        "source",
        "event_id",
        "chip_id",
        "label",
        "VV_db",
        "VH_db",
        "HAND",
        "vv_vh_db_difference",
        "vv_vh_linear_power_ratio",
    ]
    prediction_frame = test[prediction_columns].copy()
    for name, prediction in predictions.items():
        prediction_frame[f"{name}_prediction"] = prediction
    prediction_frame["Model_C_water_probability"] = selected_models["Model_C"].predict_proba(
        test.loc[:, MODEL_C_FEATURES].to_numpy(dtype=float)
    )[:, 1]
    prediction_frame.to_csv(prediction_dir / "test_predictions.csv", index=False)
    (model_dir / "preprocessing.json").write_text(
        json.dumps({"feature_sets": {name: list(columns) for name, columns in feature_sets.items()}, "config": config}, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved grouped benchmark metrics and predictions beneath %s", output_root)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="directory containing both source folders")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = run_benchmark(args.root, args.config, args.output)
    for name, value in results["test"].items():
        print(f"{name}: water F1={value['metrics']['water']['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
