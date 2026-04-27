from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DEFAULT_METADATA_PATH, DEFAULT_PREPROCESSED_PATH, MODELS_DIR
from src.feature_engineering import PreparedDataset


def ensure_artifact_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)


def save_prepared_dataset(
    dataset: PreparedDataset,
    destination: str | Path = DEFAULT_PREPROCESSED_PATH,
) -> Path:
    ensure_artifact_directories()
    destination = Path(destination)
    np.savez_compressed(
        destination,
        X_train=dataset.X_train,
        y_train_rul=dataset.y_train_rul,
        y_train_failure=dataset.y_train_failure,
        X_test=dataset.X_test,
        y_test_rul=dataset.y_test_rul,
        y_test_failure=dataset.y_test_failure,
        feature_columns=np.array(dataset.feature_columns, dtype=object),
        metadata=np.array([dataset.metadata], dtype=object),
    )
    return destination


def load_prepared_dataset(source: str | Path = DEFAULT_PREPROCESSED_PATH) -> PreparedDataset:
    source = Path(source)
    bundle = np.load(source, allow_pickle=True)
    return PreparedDataset(
        X_train=bundle["X_train"],
        y_train_rul=bundle["y_train_rul"],
        y_train_failure=bundle["y_train_failure"],
        X_test=bundle["X_test"],
        y_test_rul=bundle["y_test_rul"],
        y_test_failure=bundle["y_test_failure"],
        feature_columns=bundle["feature_columns"].tolist(),
        metadata=bundle["metadata"][0].item() if hasattr(bundle["metadata"][0], "item") else bundle["metadata"][0],
    )


def save_metadata(metadata: dict[str, Any], destination: str | Path = DEFAULT_METADATA_PATH) -> Path:
    ensure_artifact_directories()
    destination = Path(destination)
    destination.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination


def load_metadata(source: str | Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    source = Path(source)
    return json.loads(source.read_text(encoding="utf-8"))
