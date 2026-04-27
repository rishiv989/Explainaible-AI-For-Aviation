from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from src.data_loader import load_default_cmapss_dataset
from src.feature_engineering import prepare_single_split
from src.rul_utils import final_window_indices


@lru_cache(maxsize=8)
def load_replay_bundle(subset: str = "FD002", split: str = "test") -> dict[str, Any]:
    subset = subset.upper()
    split = split.lower()
    dataset = load_default_cmapss_dataset(subset)
    source_df = dataset.test if split == "test" else dataset.train
    X, y_rul, y_failure, metadata, feature_columns = prepare_single_split(
        source_df,
        dataset.train,
    )
    unit_ids = sorted({item["unit"] for item in metadata})
    return {
        "subset": subset,
        "split": split,
        "X": X,
        "y_rul": y_rul,
        "y_failure": y_failure,
        "metadata": metadata,
        "feature_columns": feature_columns,
        "unit_ids": unit_ids,
    }


def list_available_replays() -> dict[str, Any]:
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    options: list[dict[str, Any]] = []
    for subset in subsets:
        replay = load_replay_bundle(subset, "test")
        options.append(
            {
                "subset": subset,
                "split": "test",
                "unit_count": len(replay["unit_ids"]),
                "window_count": int(len(replay["metadata"])),
                "sample_units": replay["unit_ids"][:10],
            }
        )
    return {"datasets": options}


def unit_sequences(subset: str = "FD002", split: str = "test", unit_id: int | None = None) -> dict[str, Any]:
    replay = load_replay_bundle(subset, split)
    metadata = replay["metadata"]
    if unit_id is None:
        unit_id = int(metadata[0]["unit"])
    indices = [index for index, item in enumerate(metadata) if int(item["unit"]) == int(unit_id)]
    if not indices:
        raise ValueError(f"Unit {unit_id} is not available in {subset} {split}.")
    return {
        "subset": replay["subset"],
        "split": replay["split"],
        "unit_id": int(unit_id),
        "indices": indices,
        "X": replay["X"][indices],
        "y_rul": replay["y_rul"][indices],
        "y_failure": replay["y_failure"][indices],
        "metadata": [metadata[index] for index in indices],
        "feature_columns": replay["feature_columns"],
    }


def fleet_sequences(subset: str = "FD002", split: str = "test") -> dict[str, Any]:
    replay = load_replay_bundle(subset, split)
    final_indices = final_window_indices(replay["metadata"])
    return {
        "subset": replay["subset"],
        "split": replay["split"],
        "indices": final_indices,
        "X": replay["X"][final_indices],
        "y_rul": replay["y_rul"][final_indices],
        "y_failure": replay["y_failure"][final_indices],
        "metadata": [replay["metadata"][index] for index in final_indices],
    }
