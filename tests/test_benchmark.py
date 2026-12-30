from __future__ import annotations

import tempfile
import unittest
import json
import csv
from pathlib import Path

from floodscope.data.loader import PixelSample
from floodscope.evaluation.metrics import evaluate_predictions
from floodscope.evaluation.splits import split_samples
from floodscope.models.otsu import fit_otsu_model, predict_otsu
from floodscope.models.random_forest import load_model, save_model, tune_random_forest
from floodscope.visualization.error_analysis import run_error_analysis


class BenchmarkTests(unittest.TestCase):
    def test_otsu_fits_threshold_and_direction_from_training_data(self) -> None:
        values = [0.0] * 10 + [10.0] * 10
        labels = [1] * 10 + [0] * 10
        model = fit_otsu_model(values, labels, "VV_db", bins=16)
        prediction = predict_otsu(values, model)
        self.assertEqual(model.direction, "less")
        self.assertEqual(model.training_direction_f1, 1.0)
        self.assertEqual(prediction.tolist(), labels)

    def test_metrics_report_water_and_background(self) -> None:
        result = evaluate_predictions([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(result["confusion_matrix_labels_0_1"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["water"]["f1"], 0.8)
        self.assertAlmostEqual(result["background"]["f1"], 2 / 3)

    def test_group_split_keeps_rows_from_each_group_together(self) -> None:
        samples = []
        for case in ("case95", "case96", "case97", "case98", "case99"):
            samples.append(PixelSample("InHouse_samples", f"{case}.csv", 2, -12, -20, 1, 1, case, "chip-a"))
        for chip in range(10):
            samples.append(PixelSample("Sen1Flood11_samples", "sen.csv", chip + 2, -12, -20, 1, chip % 2, "USA", str(chip)))
        config = {
            "random_seed": 42,
            "inhouse_event_split": {
                "train": ["case95", "case96", "case97"],
                "validation": ["case99"],
                "test": ["case98"],
            },
            "sen1_chip_split": {"train_fraction": 0.6, "validation_fraction": 0.2},
        }
        result = split_samples(tuple(samples), config)
        partitions = {
            "train": set(result.train_indices),
            "validation": set(result.validation_indices),
            "test": set(result.test_indices),
        }
        self.assertEqual(sum(map(len, partitions.values())), len(samples))
        self.assertFalse(partitions["train"] & partitions["validation"])
        self.assertFalse(partitions["train"] & partitions["test"])
        self.assertFalse(partitions["validation"] & partitions["test"])

    def test_random_forest_tunes_on_validation_and_can_be_persisted(self) -> None:
        x_train = [[float(i), float(i % 2)] for i in range(20)]
        y_train = [i % 2 for i in range(20)]
        x_validation = [[20.0, 0.0], [21.0, 1.0], [22.0, 0.0], [23.0, 1.0]]
        y_validation = [0, 1, 0, 1]
        tuned = tune_random_forest(
            x_train,
            y_train,
            x_validation,
            y_validation,
            parameter_grid=[{"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 1}],
            random_seed=42,
            n_jobs=1,
        )
        self.assertGreaterEqual(tuned.validation_f1, 0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.joblib")
            save_model(tuned.model, path)
            loaded = load_model(path)
            self.assertEqual(loaded.predict(x_validation).tolist(), tuned.model.predict(x_validation).tolist())

    def test_error_analysis_counts_false_detections_and_misses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction_path = root / "predictions.csv"
            rows = [
                {"source": "InHouse_samples", "event_id": "case98", "chip_id": "a", "label": 0, "Model_C_prediction": 0, "Model_C_water_probability": 0.1},
                {"source": "InHouse_samples", "event_id": "case98", "chip_id": "a", "label": 0, "Model_C_prediction": 1, "Model_C_water_probability": 0.8},
                {"source": "InHouse_samples", "event_id": "case98", "chip_id": "a", "label": 1, "Model_C_prediction": 0, "Model_C_water_probability": 0.2},
                {"source": "InHouse_samples", "event_id": "case98", "chip_id": "a", "label": 1, "Model_C_prediction": 1, "Model_C_water_probability": 0.9},
            ]
            with prediction_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            benchmark_path = root / "benchmark.json"
            benchmark_path.write_text(
                json.dumps({"test": {"Model_C": {"feature_importances": {"VV_db": 0.7}}}}),
                encoding="utf-8",
            )
            summary = run_error_analysis(prediction_path, benchmark_path, root / "analysis")
            self.assertEqual(summary["false_positive_rows"], 1)
            self.assertEqual(summary["false_negative_rows"], 1)
            self.assertTrue((root / "analysis" / "false_positives.csv").is_file())
            self.assertTrue((root / "analysis" / "false_negatives.csv").is_file())


if __name__ == "__main__":
    unittest.main()
