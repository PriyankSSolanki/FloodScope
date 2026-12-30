from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from floodscope.data import DatasetValidationError, load_dataset
from floodscope.features import build_feature_frame


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        write_csv(
            self.root / "InHouse_samples" / "inhouse.csv",
            ["VV_db", "VH_db", "HAND", "label", "case_id", "chip_id"],
            [["-12.1", "-19.4", "1.2", "1", "case95", "r0_c0"], ["-8.0", "-16.0", "4.0", "0", "case95", "r0_c0"]],
        )
        write_csv(
            self.root / "Sen1Flood11_samples" / "sen.csv",
            ["VV_db", "VH_db", "HAND", "label", "country", "chip_id"],
            [["-15.0", "-22.0", "2.0", "1", "USA", "12345"]],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_loads_both_source_schemas_and_profiles_groups(self) -> None:
        bundle = load_dataset(self.root)
        self.assertEqual(bundle.profile.file_count, 2)
        self.assertEqual(bundle.profile.row_count, 3)
        self.assertEqual(bundle.profile.label_counts, {0: 1, 1: 2})
        self.assertEqual(bundle.profile.source_event_counts["InHouse_samples"], 1)
        self.assertEqual(bundle.profile.source_chip_counts["Sen1Flood11_samples"], 1)
        self.assertEqual(bundle.samples[0].event_id, "case95")
        self.assertEqual(bundle.samples[-1].event_id, "USA")

    def test_rejects_invalid_labels(self) -> None:
        write_csv(
            self.root / "InHouse_samples" / "bad.csv",
            ["VV_db", "VH_db", "HAND", "label", "case_id", "chip_id"],
            [["-10", "-18", "0", "2", "case95", "r0_c0"]],
        )
        with self.assertRaisesRegex(DatasetValidationError, "binary label"):
            load_dataset(self.root)

    def test_rejects_nonfinite_measurements(self) -> None:
        write_csv(
            self.root / "InHouse_samples" / "bad.csv",
            ["VV_db", "VH_db", "HAND", "label", "case_id", "chip_id"],
            [["NaN", "-18", "0", "1", "case95", "r0_c0"]],
        )
        with self.assertRaisesRegex(DatasetValidationError, "must be finite"):
            load_dataset(self.root)

    def test_rejects_schema_drift(self) -> None:
        write_csv(
            self.root / "InHouse_samples" / "bad.csv",
            ["VV_db", "VH_db", "HAND", "label", "case_id", "clip_id"],
            [["-10", "-18", "0", "1", "case95", "r0_c0"]],
        )
        with self.assertRaisesRegex(DatasetValidationError, "schema mismatch"):
            load_dataset(self.root)

    def test_engineered_ratio_is_computed_from_db_difference(self) -> None:
        bundle = load_dataset(self.root)
        frame = build_feature_frame(bundle.samples)
        self.assertAlmostEqual(frame.loc[0, "vv_vh_db_difference"], 7.3)
        self.assertAlmostEqual(frame.loc[0, "vv_vh_linear_power_ratio"], 10 ** (7.3 / 10))
        self.assertNotIn("vv_vh_db_ratio", frame.columns)


if __name__ == "__main__":
    unittest.main()
