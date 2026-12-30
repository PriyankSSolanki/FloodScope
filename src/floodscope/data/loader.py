"""Schema-aware loading for the HydroShare FloodScope sample CSVs."""

from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """A source directory and its event identifier column."""

    directory: str
    event_column: str


DEFAULT_SOURCES = (
    SourceSpec("InHouse_samples", "case_id"),
    SourceSpec("Sen1Flood11_samples", "country"),
)
FEATURE_COLUMNS = ("VV_db", "VH_db", "HAND")
COMMON_COLUMNS = (*FEATURE_COLUMNS, "label", "chip_id")


@dataclass(frozen=True, slots=True)
class PixelSample:
    """One labelled tabular pixel observation; it has no spatial coordinates."""

    source: str
    file: str
    row_number: int
    vv_db: float
    vh_db: float
    hand: float
    label: int
    event_id: str
    chip_id: str


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    """Summary of the loaded sample rows and source-specific schemas."""

    file_count: int
    row_count: int
    duplicate_row_count: int
    label_counts: dict[int, int]
    source_row_counts: dict[str, int]
    source_file_counts: dict[str, int]
    source_label_counts: dict[str, dict[int, int]]
    source_event_counts: dict[str, int]
    source_chip_counts: dict[str, int]
    feature_statistics: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Loaded pixel rows with an accompanying profile."""

    samples: tuple[PixelSample, ...]
    profile: DatasetProfile


class DatasetValidationError(ValueError):
    """Raised when an input CSV violates the declared dataset schema."""


def _parse_finite_float(value: str | None, *, path: Path, row_number: int, column: str) -> float:
    if value is None or not value.strip():
        raise DatasetValidationError(f"{path}:{row_number}: {column} is missing")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise DatasetValidationError(f"{path}:{row_number}: {column} is not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise DatasetValidationError(f"{path}:{row_number}: {column} must be finite, got {value!r}")
    return parsed


def _parse_label(value: str | None, *, path: Path, row_number: int) -> int:
    if value is None or not value.strip():
        raise DatasetValidationError(f"{path}:{row_number}: label is missing")
    try:
        numeric = float(value)
    except ValueError as exc:
        raise DatasetValidationError(f"{path}:{row_number}: label is not numeric: {value!r}") from exc
    if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
        raise DatasetValidationError(f"{path}:{row_number}: expected binary label 0 or 1, got {value!r}")
    return int(numeric)


def _nonempty(value: str | None, *, path: Path, row_number: int, column: str) -> str:
    if value is None or not value.strip():
        raise DatasetValidationError(f"{path}:{row_number}: {column} is missing")
    return value.strip()


def _stats(values: Iterable[float]) -> dict[str, float]:
    data = list(values)
    if not data:
        return {}
    ordered = sorted(data)

    def quantile(fraction: float) -> float:
        index = round((len(ordered) - 1) * fraction)
        return ordered[index]

    return {
        "min": ordered[0],
        "q1": quantile(0.25),
        "median": statistics.median(data),
        "mean": sum(data) / len(data),
        "q3": quantile(0.75),
        "max": ordered[-1],
    }


def load_dataset(
    root: str | Path,
    *,
    sources: tuple[SourceSpec, ...] = DEFAULT_SOURCES,
) -> DatasetBundle:
    """Load and validate all CSVs in the configured source directories.

    The loader accepts the two observed source-specific schemas: in-house rows
    use ``case_id`` and Sen1Floods11 rows use ``country``. The observed CSV
    field is ``chip_id`` (the HydroShare README calls it ``clip_id``).
    Unexpected columns fail explicitly so schema drift cannot pass silently.
    """

    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise DatasetValidationError(f"dataset root is not a directory: {root_path}")

    samples: list[PixelSample] = []
    duplicate_keys: Counter[tuple[str, tuple[str, ...]]] = Counter()
    source_rows: Counter[str] = Counter()
    source_files: Counter[str] = Counter()
    source_labels: dict[str, Counter[int]] = {source.directory: Counter() for source in sources}
    source_events: dict[str, set[str]] = {source.directory: set() for source in sources}
    source_chips: dict[str, set[str]] = {source.directory: set() for source in sources}
    feature_values: dict[str, dict[str, list[float]]] = {
        source.directory: {column: [] for column in FEATURE_COLUMNS} for source in sources
    }

    for source in sources:
        source_path = root_path / source.directory
        if not source_path.is_dir():
            raise DatasetValidationError(f"expected source directory is missing: {source_path}")
        paths = sorted(source_path.glob("*.csv"))
        if not paths:
            raise DatasetValidationError(f"no CSV files found in source directory: {source_path}")
        required = set(COMMON_COLUMNS) | {source.event_column}
        allowed = required

        for path in paths:
            try:
                handle = path.open("r", newline="", encoding="utf-8-sig")
            except OSError as exc:
                raise DatasetValidationError(f"cannot open {path}: {exc}") from exc

            with handle:
                reader = csv.DictReader(handle)
                header = reader.fieldnames
                if not header:
                    raise DatasetValidationError(f"{path}: missing CSV header")
                if len(header) != len(set(header)):
                    raise DatasetValidationError(f"{path}: duplicate column names in header")
                missing = required - set(header)
                unexpected = set(header) - allowed
                if missing or unexpected:
                    raise DatasetValidationError(
                        f"{path}: schema mismatch; missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                    )

                source_files[source.directory] += 1
                for row_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise DatasetValidationError(f"{path}:{row_number}: row has more values than the header")
                    source_name = source.directory
                    vv_db = _parse_finite_float(row.get("VV_db"), path=path, row_number=row_number, column="VV_db")
                    vh_db = _parse_finite_float(row.get("VH_db"), path=path, row_number=row_number, column="VH_db")
                    hand = _parse_finite_float(row.get("HAND"), path=path, row_number=row_number, column="HAND")
                    label = _parse_label(row.get("label"), path=path, row_number=row_number)
                    event_id = _nonempty(row.get(source.event_column), path=path, row_number=row_number, column=source.event_column)
                    chip_id = _nonempty(row.get("chip_id"), path=path, row_number=row_number, column="chip_id")

                    duplicate_keys[(source_name, tuple((row.get(column) or "").strip() for column in header))] += 1
                    sample = PixelSample(
                        source=source_name,
                        file=path.relative_to(root_path).as_posix(),
                        row_number=row_number,
                        vv_db=vv_db,
                        vh_db=vh_db,
                        hand=hand,
                        label=label,
                        event_id=event_id,
                        chip_id=chip_id,
                    )
                    samples.append(sample)
                    source_rows[source_name] += 1
                    source_labels[source_name][label] += 1
                    source_events[source_name].add(event_id)
                    source_chips[source_name].add(chip_id)
                    feature_values[source_name]["VV_db"].append(vv_db)
                    feature_values[source_name]["VH_db"].append(vh_db)
                    feature_values[source_name]["HAND"].append(hand)

    total_labels = Counter(sample.label for sample in samples)
    profile = DatasetProfile(
        file_count=sum(source_files.values()),
        row_count=len(samples),
        duplicate_row_count=sum(count - 1 for count in duplicate_keys.values() if count > 1),
        label_counts=dict(sorted(total_labels.items())),
        source_row_counts=dict(source_rows),
        source_file_counts=dict(source_files),
        source_label_counts={name: dict(sorted(counts.items())) for name, counts in source_labels.items()},
        source_event_counts={name: len(values) for name, values in source_events.items()},
        source_chip_counts={name: len(values) for name, values in source_chips.items()},
        feature_statistics={
            name: {column: _stats(values) for column, values in feature_values[name].items() if values}
            for name in feature_values
        },
    )
    if not samples:
        raise DatasetValidationError("no sample rows were loaded")
    return DatasetBundle(samples=tuple(samples), profile=profile)
