"""Country-held-out raster benchmark and georeferenced error products."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

from floodscope.evaluation.metrics import evaluate_predictions, timed_predict
from floodscope.models.otsu import fit_otsu_model, model_to_dict, predict_otsu
from floodscope.models.random_forest import save_model, tune_random_forest
from floodscope.geospatial.raster import RasterChip, raster_features, read_raster_pair, write_geotiff

LOGGER = logging.getLogger(__name__)
RASTER_FEATURES = ("VV_db", "VH_db", "vv_vh_db_difference", "vv_vh_linear_power_ratio")


def _chip_paths(root: Path, record: dict[str, str]) -> tuple[Path, Path]:
    partition = record["partition"]
    return (
        root / "chips" / partition / "S1Hand" / record["s1_file"],
        root / "chips" / partition / "LabelHand" / record["label_file"],
    )


def _sample_training_pixels(chip: RasterChip, per_class: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    flat_valid = chip.valid_mask.ravel()
    flat_labels = chip.labels.ravel()
    flat_features = raster_features(chip.vv_db, chip.vh_db).reshape(-1, len(RASTER_FEATURES))
    selected = []
    for label in (0, 1):
        candidates = np.flatnonzero(flat_valid & (flat_labels == label))
        count = min(per_class, len(candidates))
        if count:
            selected.append(rng.choice(candidates, size=count, replace=False))
    if not selected:
        return np.empty((0, len(RASTER_FEATURES)), dtype=np.float32), np.empty((0,), dtype=np.uint8)
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return flat_features[indices], flat_labels[indices].astype(np.uint8)


def _sample_otsu_pixels(chip: RasterChip, maximum: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat_valid = chip.valid_mask.ravel()
    indices = np.flatnonzero(flat_valid)
    if len(indices) > maximum:
        indices = rng.choice(indices, size=maximum, replace=False)
    return chip.vv_db.ravel()[indices], chip.vh_db.ravel()[indices], chip.labels.ravel()[indices].astype(np.uint8)


def _scene_products(chip: RasterChip, prediction: np.ndarray, output_root: Path, stem: str) -> dict[str, str]:
    valid = chip.valid_mask
    truth = chip.labels.astype(np.uint8, copy=True)
    truth[~valid] = 255
    fp = np.full(chip.labels.shape, 255, dtype=np.uint8)
    fn = np.full(chip.labels.shape, 255, dtype=np.uint8)
    comparison = np.full(chip.labels.shape, 255, dtype=np.uint8)
    y = chip.labels[valid]
    pred = prediction[valid]
    comparison[valid] = np.where(y == 0, np.where(pred == 0, 0, 1), np.where(pred == 0, 2, 3)).astype(np.uint8)
    fp[valid] = ((y == 0) & (pred == 1)).astype(np.uint8)
    fn[valid] = ((y == 1) & (pred == 0)).astype(np.uint8)
    paths = {
        "ground_truth": output_root / "ground_truth" / f"{stem}_ground_truth.tif",
        "prediction": output_root / "predictions" / f"{stem}_rf.tif",
        "false_positive": output_root / "false_positive" / f"{stem}_false_positive.tif",
        "false_negative": output_root / "false_negative" / f"{stem}_false_negative.tif",
        "comparison": output_root / "comparison" / f"{stem}_comparison.tif",
    }
    for key, array in (("ground_truth", truth), ("prediction", prediction), ("false_positive", fp), ("false_negative", fn), ("comparison", comparison)):
        write_geotiff(paths[key], array, chip.profile, tags={"source_chip": stem, "product": key})
    return {key: str(path.relative_to(output_root)).replace("\\", "/") for key, path in paths.items()}


def _save_scene_figure(chip: RasterChip, prediction: np.ndarray, output: Path, title: str) -> None:
    bounds = rasterio.transform.array_bounds(chip.profile["height"], chip.profile["width"], chip.profile["transform"])
    extent = (bounds[0], bounds[2], bounds[1], bounds[3])
    valid = chip.valid_mask
    ground = np.ma.masked_where(~valid, chip.labels)
    predicted = np.ma.masked_where(~valid, prediction)
    comparison = np.full(chip.labels.shape, np.nan, dtype=float)
    y = chip.labels[valid]
    p = prediction[valid]
    comparison[valid] = np.where(y == 0, np.where(p == 0, 0, 1), np.where(p == 0, 2, 3))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    vv = np.ma.masked_invalid(chip.vv_db)
    low, high = np.nanpercentile(chip.vv_db[valid], [2, 98])
    axes[0, 0].imshow(vv, cmap="gray", vmin=low, vmax=high, extent=extent)
    axes[0, 0].set_title("Sentinel-1 VV (dB)")
    axes[0, 1].imshow(ground, cmap=ListedColormap(["#e7ecef", "#168aad"]), vmin=0, vmax=1, extent=extent)
    axes[0, 1].set_title("Hand label: land / water")
    axes[1, 0].imshow(predicted, cmap=ListedColormap(["#e7ecef", "#168aad"]), vmin=0, vmax=1, extent=extent)
    axes[1, 0].set_title("Random Forest prediction")
    axes[1, 1].imshow(comparison, cmap=ListedColormap(["#c9d6df", "#e76f51", "#f4a261", "#2a9d8f"]), vmin=0, vmax=3, extent=extent)
    axes[1, 1].set_title("TN / false positive / false negative / TP")
    for axis in axes.flat:
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_geospatial_benchmark(
    data_root: str | Path,
    config_path: str | Path,
    output_root: str | Path,
) -> dict:
    """Train on training countries, tune on validation country, test on a new country."""

    root = Path(data_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    manifest_path = root / "chip_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sen1Floods11 chip manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(config["random_seed"]))

    train_x, train_y = [], []
    otsu_vv, otsu_vh, otsu_y = [], [], []
    train_valid_pixels = 0
    for record in manifest["train"]:
        chip = read_raster_pair(*_chip_paths(root, record))
        train_valid_pixels += int(chip.valid_mask.sum())
        x, y = _sample_training_pixels(chip, int(config["pixels_per_class_per_train_chip"]), rng)
        if len(y):
            train_x.append(x)
            train_y.append(y)
        vv, vh, labels = _sample_otsu_pixels(chip, 20000, rng)
        otsu_vv.append(vv)
        otsu_vh.append(vh)
        otsu_y.append(labels)
    if not train_x:
        raise ValueError("no valid training pixels found in selected raster chips")
    x_train, y_train = np.concatenate(train_x), np.concatenate(train_y)
    vv_train, vh_train, y_otsu = np.concatenate(otsu_vv), np.concatenate(otsu_vh), np.concatenate(otsu_y)
    otsu_vv_model = fit_otsu_model(vv_train, y_otsu, "VV")
    otsu_vh_model = fit_otsu_model(vh_train, y_otsu, "VH")

    val_x, val_y = [], []
    val_rows = []
    validation_valid_pixels = 0
    for record in manifest["validation"]:
        chip = read_raster_pair(*_chip_paths(root, record))
        validation_valid_pixels += int(chip.valid_mask.sum())
        x = raster_features(chip.vv_db, chip.vh_db)[chip.valid_mask]
        y = chip.labels[chip.valid_mask].astype(np.uint8)
        val_x.append(x)
        val_y.append(y)
        val_rows.append((record, chip, x, y))
    x_validation, y_validation = np.concatenate(val_x), np.concatenate(val_y)
    forest_config = config["random_forest"]
    tuned = tune_random_forest(
        x_train,
        y_train,
        x_validation,
        y_validation,
        parameter_grid=forest_config["parameter_grid"],
        random_seed=int(config["random_seed"]),
        class_weight=forest_config.get("class_weight", "balanced_subsample"),
        n_jobs=int(forest_config.get("n_jobs", -1)),
    )

    validation_predictions = {
        "Otsu_VV": np.concatenate([predict_otsu(chip.vv_db[chip.valid_mask], otsu_vv_model) for _, chip, _, _ in val_rows]),
        "Otsu_VH": np.concatenate([predict_otsu(chip.vh_db[chip.valid_mask], otsu_vh_model) for _, chip, _, _ in val_rows]),
        "Raster_RF": tuned.model.predict(x_validation),
    }

    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(tuned.model, str(model_dir / "sen1floods11_raster_rf.joblib"))

    aggregate_truth = []
    aggregate_predictions = {"Otsu_VV": [], "Otsu_VH": [], "Raster_RF": []}
    per_scene = {}
    inference_seconds = {key: 0.0 for key in aggregate_predictions}
    total_test_valid = 0
    for record in manifest["test"]:
        chip = read_raster_pair(*_chip_paths(root, record))
        truth = chip.labels[chip.valid_mask].astype(np.uint8)
        vv_valid = chip.vv_db[chip.valid_mask]
        vh_valid = chip.vh_db[chip.valid_mask]
        x = raster_features(chip.vv_db, chip.vh_db)[chip.valid_mask]
        start = perf_counter()
        vv_prediction = predict_otsu(vv_valid, otsu_vv_model)
        inference_seconds["Otsu_VV"] += perf_counter() - start
        start = perf_counter()
        vh_prediction = predict_otsu(vh_valid, otsu_vh_model)
        inference_seconds["Otsu_VH"] += perf_counter() - start
        rf_prediction, elapsed = timed_predict(tuned.model, x)
        inference_seconds["Raster_RF"] += elapsed
        aggregate_truth.append(truth)
        for name, prediction in (("Otsu_VV", vv_prediction), ("Otsu_VH", vh_prediction), ("Raster_RF", rf_prediction)):
            aggregate_predictions[name].append(prediction)
        scene_name = f"{record['country']}_{record['chip_id']}"
        per_scene[scene_name] = {
            name: evaluate_predictions(truth, prediction)
            for name, prediction in (("Otsu_VV", vv_prediction), ("Otsu_VH", vh_prediction), ("Raster_RF", rf_prediction))
        }
        total_test_valid += len(truth)
        if record["partition"] == "test":
            rf_map = np.full(chip.labels.shape, 255, dtype=np.uint8)
            rf_map[chip.valid_mask] = rf_prediction
            products = _scene_products(chip, rf_map, output, scene_name)
            _save_scene_figure(chip, rf_map, output / "maps" / f"{scene_name}_comparison.png", f"Held-out test scene: {scene_name}")
            per_scene[scene_name]["geotiff_outputs"] = products

    y_test = np.concatenate(aggregate_truth)
    results = {
        "data_source": "Official Sen1Floods11 v1.1 HandLabeled S1Hand and LabelHand GeoTIFFs",
        "training_country_groups": sorted({record["country"] for record in manifest["train"]}),
        "validation_country_groups": sorted({record["country"] for record in manifest["validation"]}),
        "test_country_groups": sorted({record["country"] for record in manifest["test"]}),
        "chip_counts": {key: len(value) for key, value in manifest.items()},
        "valid_pixel_counts": {
            "train_scenes": train_valid_pixels,
            "validation_scenes": validation_valid_pixels,
            "test_scenes": total_test_valid,
            "rf_training_sample_rows": int(len(y_train)),
        },
        "labels": {"water": 1, "non_water": 0, "nodata": -1},
        "validation": {
            name: evaluate_predictions(y_validation, prediction)
            for name, prediction in validation_predictions.items()
        },
        "test": {
            name: {
                "metrics": evaluate_predictions(y_test, np.concatenate(predictions)),
                "inference_seconds_total": inference_seconds[name],
            }
            for name, predictions in aggregate_predictions.items()
        },
        "otsu_models": {"VV": model_to_dict(otsu_vv_model), "VH": model_to_dict(otsu_vh_model)},
        "random_forest": {
            "features": ["VV_db", "VH_db", "vv_vh_db_difference", "vv_vh_linear_power_ratio"],
            "selected_parameters": tuned.parameters,
            "validation_water_f1": tuned.validation_f1,
            "feature_importances": {name: float(value) for name, value in zip(RASTER_FEATURES, tuned.model.feature_importances_)},
        },
        "per_test_scene": per_scene,
        "geospatial_integrity": "Each output preserves the paired source raster CRS, transform, dimensions, and chip footprint. Label nodata is preserved as output nodata 255.",
        "limitations": [
            "This is a country-held-out sample of the hand-labeled Sen1Floods11 chips, not the entire 14 GB bucket.",
            "The raster S1Hand assets contain VV and VH but no HAND band; raster Random Forest uses VV, VH, dB difference, and linear power ratio.",
            "Country-held-out results describe this small selected chip sample and should not be generalized to every flood event.",
        ],
    }
    (output / "geospatial_benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (model_dir / "preprocessing.json").write_text(
        json.dumps({"features": list(RASTER_FEATURES), "label_nodata": -1, "output_nodata": 255, "config": config}, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Wrote country-held-out raster metrics and georeferenced outputs beneath %s", output)
    return results

