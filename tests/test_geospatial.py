from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from floodscope.data.sen1floods11 import select_country_heldout_pairs
from floodscope.geospatial.raster import raster_features, read_raster_pair, write_geotiff


class GeoSpatialTests(unittest.TestCase):
    def test_pair_reader_features_and_geotiff_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            transform = from_origin(-80.0, 10.0, 0.01, 0.01)
            profile = {
                "driver": "GTiff", "height": 2, "width": 3, "count": 2,
                "dtype": "float32", "crs": "EPSG:4326", "transform": transform,
                "nodata": np.nan,
            }
            s1_path, label_path = root / "s1.tif", root / "labels.tif"
            with rasterio.open(s1_path, "w", **profile) as dst:
                dst.write(np.full((2, 3), -10, dtype=np.float32), 1)
                dst.write(np.full((2, 3), -20, dtype=np.float32), 2)
            label_profile = profile | {"count": 1, "dtype": "int16", "nodata": -1}
            with rasterio.open(label_path, "w", **label_profile) as dst:
                dst.write(np.array([[0, 1, -1], [1, 0, 1]], dtype=np.int16), 1)
            chip = read_raster_pair(s1_path, label_path)
            self.assertEqual(int(chip.valid_mask.sum()), 5)
            features = raster_features(chip.vv_db, chip.vh_db)
            self.assertEqual(features.shape, (2, 3, 4))
            self.assertAlmostEqual(float(features[0, 0, 3]), 10.0)
            result = root / "result.tif"
            write_geotiff(result, np.zeros((2, 3), dtype=np.uint8), chip.profile)
            with rasterio.open(result) as actual, rasterio.open(s1_path) as source:
                self.assertEqual(actual.crs, source.crs)
                self.assertEqual(actual.transform, source.transform)
                self.assertEqual(actual.shape, source.shape)
                self.assertEqual(actual.nodata, 255)

    def test_country_selection_is_disjoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "flood_train_data.csv").write_text(
                "Ghana_1_S1Hand.tif,Ghana_1_LabelHand.tif\nIndia_2_S1Hand.tif,India_2_LabelHand.tif\n", encoding="utf-8")
            (root / "flood_valid_data.csv").write_text(
                "Paraguay_3_S1Hand.tif,Paraguay_3_LabelHand.tif\n", encoding="utf-8")
            (root / "flood_test_data.csv").write_text(
                "USA_4_S1Hand.tif,USA_4_LabelHand.tif\n", encoding="utf-8")
            selected = select_country_heldout_pairs(root, {
                "train_countries": ["Ghana", "India"], "validation_country": "Paraguay",
                "test_country": "USA", "max_train_chips_per_country": 1,
                "max_validation_chips": 1, "max_test_chips": 1,
            })
            self.assertEqual([len(selected[key]) for key in ("train", "validation", "test")], [2, 1, 1])


if __name__ == "__main__":
    unittest.main()

