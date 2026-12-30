"""Leakage-free deterministic feature construction for CSV pixel samples."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from floodscope.data.loader import PixelSample

MODEL_A_FEATURES = ("VV_db", "VH_db")
MODEL_B_FEATURES = ("VV_db", "VH_db", "HAND")
ENGINEERED_FEATURES = ("vv_vh_db_difference", "vv_vh_linear_power_ratio")
MODEL_C_FEATURES = (*MODEL_B_FEATURES, *ENGINEERED_FEATURES)
ALL_FEATURES = MODEL_C_FEATURES


def build_feature_frame(samples: Iterable[PixelSample]) -> pd.DataFrame:
    """Return validated model features, identifiers, and labels.

    The difference of dB measurements is retained as a dB contrast. Its
    exponentiated form is the corresponding linear VV/VH power ratio; dB
    measurements themselves are never divided. No learned preprocessing is
    performed here, so this deterministic step can be applied consistently to
    train, validation, and test rows without fitting on held-out data.
    """

    rows = [
        {
            "source": sample.source,
            "file": sample.file,
            "row_number": sample.row_number,
            "event_id": sample.event_id,
            "chip_id": sample.chip_id,
            "VV_db": sample.vv_db,
            "VH_db": sample.vh_db,
            "HAND": sample.hand,
            "label": sample.label,
        }
        for sample in samples
    ]
    if not rows:
        raise ValueError("cannot construct features from an empty sample collection")

    frame = pd.DataFrame.from_records(rows)
    difference = frame["VV_db"] - frame["VH_db"]
    frame["vv_vh_db_difference"] = difference
    frame["vv_vh_linear_power_ratio"] = np.power(10.0, difference / 10.0)
    engineered = frame.loc[:, ENGINEERED_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(engineered).all():
        raise ValueError("engineered VV/VH features contain non-finite values")
    return frame
