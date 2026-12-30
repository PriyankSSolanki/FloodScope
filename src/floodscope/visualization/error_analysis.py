"""Tabular error analysis for held-out sample predictions."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from floodscope.evaluation.metrics import evaluate_predictions

LOGGER = logging.getLogger(__name__)


def run_error_analysis(predictions_path: str | Path, benchmark_path: str | Path, output_dir: str | Path) -> dict:
    """Summarize false detections, misses, difficult groups, and confidence."""

    predictions = pd.read_csv(predictions_path)
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    required = {"source", "event_id", "chip_id", "label", "Model_C_prediction", "Model_C_water_probability"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction file is missing required columns: {sorted(missing)}")
    predictions["error_type"] = "correct"
    predictions.loc[(predictions["label"] == 0) & (predictions["Model_C_prediction"] == 1), "error_type"] = "false_positive"
    predictions.loc[(predictions["label"] == 1) & (predictions["Model_C_prediction"] == 0), "error_type"] = "false_negative"
    false_positives = predictions.loc[predictions["error_type"] == "false_positive"]
    false_negatives = predictions.loc[predictions["error_type"] == "false_negative"]
    false_positives.to_csv(output / "false_positives.csv", index=False)
    false_negatives.to_csv(output / "false_negatives.csv", index=False)

    group_column = predictions.apply(
        lambda row: row["event_id"] if row["source"] == "InHouse_samples" else row["chip_id"], axis=1
    )
    predictions["group"] = group_column.astype(str)
    per_group = {}
    for (source, group), rows in predictions.groupby(["source", "group"], sort=True):
        per_group[f"{source}:{group}"] = evaluate_predictions(
            rows["label"].to_numpy(), rows["Model_C_prediction"].to_numpy()
        )
    difficult = sorted(
        per_group,
        key=lambda group: (per_group[group]["water"]["f1"], group),
    )
    summary = {
        "test_rows": int(len(predictions)),
        "model": "Model_C",
        "false_positive_rows": int(len(false_positives)),
        "false_negative_rows": int(len(false_negatives)),
        "errors_by_source": {
            str(source): {
                "false_positives": int((rows["error_type"] == "false_positive").sum()),
                "false_negatives": int((rows["error_type"] == "false_negative").sum()),
            }
            for source, rows in predictions.groupby("source", sort=True)
        },
        "test_group_metrics": per_group,
        "lowest_water_f1_groups": difficult[:5],
        "confidence": {
            category: {
                "count": int(len(rows)),
                "mean_water_probability": float(rows["Model_C_water_probability"].mean()) if len(rows) else None,
                "median_water_probability": float(rows["Model_C_water_probability"].median()) if len(rows) else None,
            }
            for category, rows in predictions.groupby("error_type", sort=True)
        },
        "spatial_limit": "Rows have no coordinates or raster metadata; error tables and plots are tabular and are not spatial maps.",
    }
    (output / "error_analysis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    importance = benchmark["test"]["Model_C"]["feature_importances"]
    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    sns.barplot(x=list(importance.values()), y=list(importance.keys()), color="#356c91", ax=axis)
    axis.set(title="Model C feature importance", xlabel="Impurity-based importance", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(output / "model_c_feature_importance.png", dpi=180)
    plt.close(fig)

    figure_data = pd.DataFrame(
        [{"group": group, "water_f1": details["water"]["f1"]} for group, details in per_group.items()]
    )
    fig, axis = plt.subplots(figsize=(max(8.0, len(figure_data) * 0.85), 4.8))
    sns.barplot(data=figure_data, x="group", y="water_f1", color="#4c9078", ax=axis)
    axis.tick_params(axis="x", rotation=45)
    axis.set(title="Model C water F1 by held-out group", xlabel="Source and group", ylabel="Water F1", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(output / "model_c_group_water_f1.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.5, 4.8))
    sns.histplot(
        data=predictions,
        x="Model_C_water_probability",
        hue="error_type",
        bins=20,
        stat="density",
        common_norm=False,
        element="step",
        ax=axis,
    )
    axis.set(title="Model C water confidence by error type", xlabel="Predicted water probability", ylabel="Density")
    fig.tight_layout()
    fig.savefig(output / "model_c_confidence_by_error.png", dpi=180)
    plt.close(fig)

    LOGGER.info("Wrote tabular error analysis to %s", output)
    return summary
