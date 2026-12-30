"""Download and safely unpack the public HydroShare dataset resource."""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

RESOURCE_ID = "fb2fb1e511f7456c8379912db441845a"
RESOURCE_URL = f"https://www.hydroshare.org/hsapi/resource/{RESOURCE_ID}/"
LOGGER = logging.getLogger(__name__)


def find_dataset_root(extraction_root: str | Path) -> Path:
    """Find the extracted directory containing both sample CSV source folders."""

    root = Path(extraction_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"extraction directory not found: {root}")
    candidates = []
    for candidate in [root, *root.rglob("*")]:
        if not candidate.is_dir():
            continue
        source_dirs = (candidate / "InHouse_samples", candidate / "Sen1Flood11_samples")
        if all(path.is_dir() for path in source_dirs):
            if all(any(path.glob("*.csv")) for path in source_dirs):
                candidates.append(candidate)
    if len(candidates) != 1:
        raise ValueError(f"expected one dataset contents directory beneath {root}, found {len(candidates)}")
    return candidates[0]


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f"unsafe path in HydroShare archive: {member.filename!r}")
        archive.extractall(destination)


def download_and_extract(
    archive_path: str | Path,
    extraction_root: str | Path,
    *,
    refresh: bool = False,
) -> Path:
    """Download the public BagIt ZIP when needed and return its CSV root."""

    archive = Path(archive_path).expanduser().resolve()
    extraction = Path(extraction_root).expanduser().resolve()
    if refresh or not archive.is_file():
        LOGGER.info("Downloading HydroShare resource %s", RESOURCE_ID)
        _download(RESOURCE_URL, archive)
    if not refresh:
        try:
            return find_dataset_root(extraction)
        except (FileNotFoundError, ValueError):
            pass
    _safe_extract(archive, extraction)
    return find_dataset_root(extraction)
