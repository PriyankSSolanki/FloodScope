"""Deterministic group splits that keep event/chip observations together."""

from __future__ import annotations

import random
from dataclasses import dataclass

from floodscope.data.loader import PixelSample


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    group_assignments: dict[str, dict[str, tuple[str, ...]]]


def split_samples(samples: tuple[PixelSample, ...], config: dict) -> DatasetSplit:
    """Create fixed event and deterministic chip-level partitions.

    In-house event assignments are explicit configuration. Sen1Floods11 chips
    are shuffled as whole groups with a fixed seed because its observed
    ``country`` field has only one value. The result is a chip-held-out split,
    not a claimed geographic or event-level split for that source.
    """

    if not samples:
        raise ValueError("cannot split an empty dataset")
    assignments: dict[str, dict[str, tuple[str, ...]]] = {}
    group_for_index: dict[int, tuple[str, str]] = {}

    inhouse_cfg = config["inhouse_event_split"]
    inhouse_all = {
        value
        for sample in samples
        if sample.source == "InHouse_samples"
        for value in (sample.event_id,)
    }
    inhouse_partitions = {
        part: tuple(str(value) for value in inhouse_cfg[part])
        for part in ("train", "validation", "test")
    }
    assigned = [value for values in inhouse_partitions.values() for value in values]
    if len(assigned) != len(set(assigned)) or set(assigned) != inhouse_all:
        raise ValueError(
            "inhouse_event_split must assign every observed case_id exactly once; "
            f"observed={sorted(inhouse_all)}, assigned={sorted(assigned)}"
        )
    assignments["InHouse_samples"] = inhouse_partitions
    for part, groups in inhouse_partitions.items():
        for group in groups:
            for index, sample in enumerate(samples):
                if sample.source == "InHouse_samples" and sample.event_id == group:
                    group_for_index[index] = (part, group)

    sen_groups = sorted({sample.chip_id for sample in samples if sample.source == "Sen1Flood11_samples"})
    sen_cfg = config["sen1_chip_split"]
    train_fraction = float(sen_cfg["train_fraction"])
    validation_fraction = float(sen_cfg["validation_fraction"])
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("Sen1 chip train and validation fractions must be positive and leave a test fraction")
    random.Random(int(config["random_seed"])).shuffle(sen_groups)
    train_count = int(round(len(sen_groups) * train_fraction))
    validation_count = int(round(len(sen_groups) * validation_fraction))
    if min(train_count, validation_count, len(sen_groups) - train_count - validation_count) < 1:
        raise ValueError("not enough Sen1 chips for non-empty train, validation, and test partitions")
    sen_partitions = {
        "train": tuple(sen_groups[:train_count]),
        "validation": tuple(sen_groups[train_count : train_count + validation_count]),
        "test": tuple(sen_groups[train_count + validation_count :]),
    }
    assignments["Sen1Flood11_samples"] = sen_partitions
    for part, groups in sen_partitions.items():
        group_set = set(groups)
        for index, sample in enumerate(samples):
            if sample.source == "Sen1Flood11_samples" and sample.chip_id in group_set:
                group_for_index[index] = (part, sample.chip_id)

    indices = {part: [] for part in ("train", "validation", "test")}
    group_keys = {part: set() for part in indices}
    for index, sample in enumerate(samples):
        if index not in group_for_index:
            raise ValueError(f"row {index} from {sample.source} was not assigned to a partition")
        part, group = group_for_index[index]
        indices[part].append(index)
        group_keys[part].add((sample.source, group))
    if any(group_keys[left] & group_keys[right] for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise AssertionError("group leakage detected between split partitions")
    return DatasetSplit(
        train_indices=tuple(indices["train"]),
        validation_indices=tuple(indices["validation"]),
        test_indices=tuple(indices["test"]),
        group_assignments=assignments,
    )
