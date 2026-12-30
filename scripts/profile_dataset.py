"""Write a JSON profile for the local HydroShare sample CSV folders."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from floodscope.data import load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="directory containing both source folders")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/dataset-profile.json"),
        help="JSON report path (relative to the current directory unless absolute)",
    )
    args = parser.parse_args()

    bundle = load_dataset(args.root)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(bundle.profile), indent=2) + "\n", encoding="utf-8")
    print(f"Loaded {bundle.profile.row_count:,} rows from {bundle.profile.file_count} files")
    print(f"Profile written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
