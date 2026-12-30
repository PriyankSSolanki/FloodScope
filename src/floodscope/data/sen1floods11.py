"""Download a small, country-held-out set of official Sen1Floods11 chips."""

from __future__ import annotations

import csv
import json
import logging
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET_ROOT = "https://storage.googleapis.com/sen1floods11/v1.1/"
SPLIT_PREFIX = "splits/flood_handlabeled/"
S1_PREFIX = "data/flood_events/HandLabeled/S1Hand/"
LABEL_PREFIX = "data/flood_events/HandLabeled/LabelHand/"
LOGGER = logging.getLogger(__name__)


def _read_split(path: Path) -> list[tuple[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if any(len(row) != 2 for row in rows):
        raise ValueError(f"split manifest must have two columns per row: {path}")
    return [(row[0].strip(), row[1].strip()) for row in rows]


def select_country_heldout_pairs(split_dir: str | Path, config: dict) -> dict[str, list[tuple[str, str]]]:
    """Select disjoint country groups from official chip split manifests."""

    root = Path(split_dir)
    manifests = {}
    for key in ("train", "validation", "test"):
        path = root / f"flood_{'valid' if key == 'validation' else key}_data.csv"
        if not path.is_file():
            raise FileNotFoundError(f"official split manifest not found: {path}")
        manifests[key] = _read_split(path)

    train_countries = set(config["train_countries"])
    validation_country = str(config["validation_country"])
    test_country = str(config["test_country"])
    if train_countries & {validation_country, test_country} or validation_country == test_country:
        raise ValueError("train, validation, and test country groups must be disjoint")

    def country(name: str) -> str:
        return name.split("_", 1)[0]

    result = {"train": [], "validation": [], "test": []}
    max_train = int(config["max_train_chips_per_country"])
    for selected_country in sorted(train_countries):
        pairs = [pair for pair in manifests["train"] if country(pair[0]) == selected_country]
        result["train"].extend(pairs[:max_train])
    result["validation"] = [
        pair for pair in manifests["validation"] if country(pair[0]) == validation_country
    ][: int(config["max_validation_chips"])]
    result["test"] = [
        pair for pair in manifests["test"] if country(pair[0]) == test_country
    ][: int(config["max_test_chips"])]
    if any(not result[key] for key in result):
        raise ValueError(f"official split manifests did not provide every requested country group: { {key: len(value) for key, value in result.items()} }")
    if len({s1 for values in result.values() for s1, _ in values}) != sum(map(len, result.values())):
        raise ValueError("a chip appears in more than one partition")
    return result


def _download_object(object_name: str, destination: Path, refresh: bool) -> None:
    if destination.is_file() and not refresh:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(BUCKET_ROOT + object_name, timeout=90) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def download_country_sample(
    config_path: str | Path,
    destination_root: str | Path,
    *,
    refresh: bool = False,
    workers: int = 4,
) -> dict[str, list[dict[str, str]]]:
    """Fetch split manifests and selected paired S1/label GeoTIFFs."""

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    destination = Path(destination_root).expanduser().resolve()
    split_dir = destination / "splits"
    manifest_rows = {}
    for filename in ("flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv"):
        path = split_dir / filename
        _download_object(SPLIT_PREFIX + filename, path, refresh)
        manifest_rows[filename] = path
    selected = select_country_heldout_pairs(split_dir, config)

    tasks = []
    downloaded = {key: [] for key in selected}
    for partition, pairs in selected.items():
        for s1_name, label_name in pairs:
            country_name = s1_name.split("_", 1)[0]
            chip_id = s1_name.removeprefix(country_name + "_").removesuffix("_S1Hand.tif")
            row = {"partition": partition, "country": country_name, "chip_id": chip_id, "s1_file": s1_name, "label_file": label_name}
            downloaded[partition].append(row)
            for category, filename, prefix in (("S1Hand", s1_name, S1_PREFIX), ("LabelHand", label_name, LABEL_PREFIX)):
                local_path = destination / "chips" / partition / category / filename
                tasks.append((prefix + filename, local_path, row, category))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_download_object, object_name, local_path, refresh): (object_name, local_path)
            for object_name, local_path, _, _ in tasks
        }
        for future in as_completed(future_map):
            object_name, local_path = future_map[future]
            future.result()
            LOGGER.info("Downloaded %s (%s bytes)", object_name, local_path.stat().st_size)

    (destination / "chip_manifest.json").write_text(json.dumps(downloaded, indent=2) + "\n", encoding="utf-8")
    return downloaded

