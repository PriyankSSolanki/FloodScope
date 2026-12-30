"""Download a country-held-out sample of official Sen1Floods11 GeoTIFF pairs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from floodscope.data.sen1floods11 import download_country_sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/geospatial.json"))
    parser.add_argument("--destination", type=Path, default=Path("data/raw/sen1floods11"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true", help="redownload selected objects")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = download_country_sample(args.config, args.destination, refresh=args.refresh, workers=args.workers)
    print(f"Downloaded chips: { {key: len(value) for key, value in manifest.items()} }")
    print(f"GeoTIFF root: {args.destination.resolve() / 'chips'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

