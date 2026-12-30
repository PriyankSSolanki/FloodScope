"""Exploratory data analysis reports for the tabular HydroShare samples."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from floodscope.features import ALL_FEATURES, build_feature_frame

LOGGER = logging.getLogger(__name__)


def _outlier_summary(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for column in ALL_FEATURES:
        first = float(frame[column].quantile(0.25))
        third = float(frame[column].quantile(0.75))
        spread = third - first
        lower = first - 1.5 * spread
        upper = third + 1.5 * spread
        summary[column] = {
            "q1": first,
            "q3": third,
            "lower_iqr_fence": lower,
            "upper_iqr_fence": upper,
            "outlier_rows": int(((frame[column] < lower) | (frame[column] > upper)).sum()),
        }
    return summary


def run_eda(samples, output_dir: str | Path) -> dict[str, object]:
    """Write EDA figures and a machine-readable summary for real sample rows."""

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = build_feature_frame(samples)
    frame["label_name"] = frame["label"].map({0: "non-flooded", 1: "flooded"})
    sns.set_theme(style="whitegrid")

    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    counts = frame["label"].value_counts().sort_index()
    class_counts = pd.DataFrame(
        {"class": ["non-flooded", "flooded"], "count": [counts.get(0, 0), counts.get(1, 0)]}
    )
    sns.barplot(data=class_counts, x="class", y="count", hue="class", legend=False, ax=axis)
    axis.set(title="Sample label counts", xlabel="Class", ylabel="Rows")
    fig.tight_layout()
    fig.savefig(output / "class_balance.png", dpi=180)
    plt.close(fig)

    for column in ("VV_db", "VH_db", "HAND"):
        fig, axis = plt.subplots(figsize=(7.5, 4.8))
        sns.histplot(data=frame, x=column, hue="label_name", bins=40, element="step", stat="density", common_norm=False, ax=axis)
        axis.set_title(f"{column} distribution by class")
        fig.tight_layout()
        fig.savefig(output / f"{column.lower()}_histogram.png", dpi=180)
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(6.5, 4.5))
        sns.boxplot(data=frame, x="label_name", y=column, hue="label_name", legend=False, ax=axis)
        axis.set(title=f"{column} by label", xlabel="Class")
        fig.tight_layout()
        fig.savefig(output / f"{column.lower()}_boxplot.png", dpi=180)
        plt.close(fig)

    correlation_columns = [*ALL_FEATURES, "label"]
    fig, axis = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(frame[correlation_columns].corr(numeric_only=True), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axis)
    axis.set_title("Feature correlation matrix")
    fig.tight_layout()
    fig.savefig(output / "correlation_matrix.png", dpi=180)
    plt.close(fig)

    per_source = {}
    for source, group in frame.groupby("source", sort=True):
        per_source[source] = {
            "rows": int(len(group)),
            "label_counts": {str(int(key)): int(value) for key, value in group["label"].value_counts().sort_index().items()},
            "feature_summary": {
                column: {
                    "min": float(group[column].min()),
                    "median": float(group[column].median()),
                    "mean": float(group[column].mean()),
                    "max": float(group[column].max()),
                }
                for column in ALL_FEATURES
            },
        }
    summary: dict[str, object] = {
        "row_count": int(len(frame)),
        "label_counts": {str(int(key)): int(value) for key, value in frame["label"].value_counts().sort_index().items()},
        "per_source": per_source,
        "outlier_summary_iqr": _outlier_summary(frame),
        "warning": "EDA is descriptive and uses all inspected rows; it is not a model-selection or test-set tuning step.",
    }
    (output / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote EDA figures and summary to %s", output)
    return summary
