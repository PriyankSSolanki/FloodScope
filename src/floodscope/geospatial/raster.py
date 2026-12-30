"""Sen1Floods11 GeoTIFF loading and metadata-preserving raster output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio


@dataclass(frozen=True, slots=True)
class RasterChip:
    s1_path: Path
    label_path: Path
    vv_db: np.ndarray
    vh_db: np.ndarray
    labels: np.ndarray
    valid_mask: np.ndarray
    profile: dict


def read_raster_pair(s1_path: str | Path, label_path: str | Path) -> RasterChip:
    """Load and validate paired two-band SAR and {-1,0,1} label rasters."""

    s1_file, label_file = Path(s1_path), Path(label_path)
    with rasterio.open(s1_file) as s1, rasterio.open(label_file) as label:
        if s1.count != 2:
            raise ValueError(f"expected two VV/VH bands in {s1_file}, found {s1.count}")
        if (s1.height, s1.width) != (label.height, label.width):
            raise ValueError(f"SAR/label dimensions differ for {s1_file.name}")
        transforms_match = np.allclose(tuple(s1.transform), tuple(label.transform), rtol=0.0, atol=1e-12)
        if s1.crs != label.crs or not transforms_match:
            raise ValueError(f"SAR/label CRS or transform differs for {s1_file.name}")
        if s1.crs is None:
            raise ValueError(f"raster CRS is missing: {s1_file}")
        vv = s1.read(1, out_dtype="float32")
        vh = s1.read(2, out_dtype="float32")
        labels = label.read(1, out_dtype="int16")
        profile = s1.profile.copy()
    values = set(np.unique(labels).tolist())
    if not values.issubset({-1, 0, 1}):
        raise ValueError(f"unexpected label values in {label_file}: {sorted(values)}")
    valid = np.isfinite(vv) & np.isfinite(vh) & (labels >= 0)
    return RasterChip(s1_file, label_file, vv, vh, labels, valid, profile)


def raster_features(vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
    """Construct raster SAR features from dB bands without dividing dB values."""

    difference = vv_db.astype(np.float32, copy=False) - vh_db.astype(np.float32, copy=False)
    ratio = np.power(10.0, difference / 10.0, dtype=np.float32)
    result = np.stack([vv_db, vh_db, difference, ratio], axis=-1).astype(np.float32, copy=False)
    return result


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    reference_profile: dict,
    *,
    nodata: int = 255,
    tags: dict[str, str] | None = None,
) -> None:
    """Write a single-band uint8 GeoTIFF preserving source grid metadata."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim != 2:
        raise ValueError("GeoTIFF output must be a two-dimensional array")
    if array.shape != (reference_profile["height"], reference_profile["width"]):
        raise ValueError("output shape must match the reference raster dimensions")
    profile = reference_profile.copy()
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=nodata, compress="deflate", predictor=2)
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(array.astype(np.uint8, copy=False), 1)
        if tags:
            dst.update_tags(**tags)

