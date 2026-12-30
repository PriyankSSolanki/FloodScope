"""Run a country-held-out benchmark on Sen1Floods11 raster chips."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from floodscope.geospatial.benchmark import run_geospatial_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--config", type=Path, default=Path("configs/geospatial.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/geospatial"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = run_geospatial_benchmark(args.data, args.config, args.output)
    for name, row in results["test"].items():
        water = row["metrics"]["water"]
        print(f"{name}: IoU={water['iou']:.4f} F1={water['f1']:.4f} "
              f"precision={water['precision']:.4f} recall={water['recall']:.4f}")
    print(f"Results: {args.output.resolve() / 'geospatial_benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

