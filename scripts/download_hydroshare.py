"""Download the selected HydroShare BagIt archive and locate its CSV files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from floodscope.data.hydroshare import download_and_extract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/hydroshare-resource.zip"))
    parser.add_argument("--destination", type=Path, default=Path("data/raw/hydroshare-resource"))
    parser.add_argument("--refresh", action="store_true", help="download and extract the resource again")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset_root = download_and_extract(args.archive, args.destination, refresh=args.refresh)
    print(f"HydroShare CSV root: {dataset_root}")
    print(f"Profile it with: python scripts/profile_dataset.py --root \"{dataset_root}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
