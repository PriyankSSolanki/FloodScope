"""Generate EDA figures from the local tabular sample dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from floodscope.data import load_dataset
from floodscope.visualization.eda import run_eda


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="directory containing both source folders")
    parser.add_argument("--output", type=Path, default=Path("outputs/eda"), help="EDA output directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    bundle = load_dataset(args.root)
    summary = run_eda(bundle.samples, args.output)
    print(f"Generated EDA for {summary['row_count']:,} rows in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
