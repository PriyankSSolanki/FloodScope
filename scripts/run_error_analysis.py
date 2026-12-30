"""Run tabular false-positive, false-negative, and confidence analysis."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from floodscope.visualization.error_analysis import run_error_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("outputs/predictions/test_predictions.csv"))
    parser.add_argument("--benchmark", type=Path, default=Path("outputs/metrics/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/analysis"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run_error_analysis(args.predictions, args.benchmark, args.output)
    print(
        f"Analyzed {summary['test_rows']:,} test rows: "
        f"{summary['false_positive_rows']:,} false positives, {summary['false_negative_rows']:,} false negatives"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
