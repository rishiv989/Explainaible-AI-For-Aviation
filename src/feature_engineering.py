from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_WINDOW_SIZE,
    INFORMATIVE_SENSORS,
    LOW_VARIANCE_SENSOR_CANDIDATES,
)


@dataclass
class PreparedDataset:
    X_train: np.ndarray
    y_train_rul: np.ndarray
    y_train_failure: np.ndarray
    X_test: np.ndarray
    y_test_rul: np.ndarray
    y_test_failure: np.ndarray
    feature_columns: list[str]
    metadata: dict[str, Any]


def select_sensor_columns(
    train_df: pd.DataFrame,
    informative_sensors: list[str] | None = None,
    variance_threshold: float = 1e-6,
) -> list[str]:
    informative_sensors = informative_sensors or INFORMATIVE_SENSORS
    std = train_df[informative_sensors].std()
    selected = [column for column in informative_sensors if std[column] > variance_threshold]
    fallback = [
        column
        for column in informative_sensors
        if column not in LOW_VARIANCE_SENSOR_CANDIDATES and column in train_df.columns
    ]
    return selected or fallback


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / (denominator.replace(0, np.nan) + 1e-6)


def engineer_features(df: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    grouped = result.groupby("unit", group_keys=False)

    for sensor in sensor_columns:
        result[f"{sensor}_diff"] = grouped[sensor].diff().fillna(0.0)
        result[f"{sensor}_roll_mean_5"] = (
            grouped[sensor].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        result[f"{sensor}_roll_std_5"] = (
            grouped[sensor].rolling(window=5, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
        )
        result[f"{sensor}_roll_mean_10"] = (
            grouped[sensor].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        result[f"{sensor}_roll_std_10"] = (
            grouped[sensor].rolling(window=10, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
        )

    if {"s4", "s7"}.issubset(result.columns):
        result["temp_pressure_ratio"] = _safe_divide(result["s4"], result["s7"]).fillna(0.0)
    if {"s12", "s21"}.issubset(result.columns):
        result["speed_thrust_ratio"] = _safe_divide(result["s12"], result["s21"]).fillna(0.0)

    deviation_frame = grouped[sensor_columns].transform(
        lambda values: (values - values.mean()) / (values.std(ddof=0) + 1e-6)
    )
    weights = np.linspace(1.0, 2.0, num=len(sensor_columns))
    result["degradation_index"] = np.abs(deviation_frame).mul(weights, axis=1).sum(axis=1) / weights.sum()

    return result


def get_engineered_feature_columns(df: pd.DataFrame, sensor_columns: list[str]) -> list[str]:
    return [
        column
        for column in df.columns
        if column in sensor_columns
        or column.endswith("_diff")
        or column.endswith("_roll_mean_5")
        or column.endswith("_roll_std_5")
        or column.endswith("_roll_mean_10")
        or column.endswith("_roll_std_10")
        or column in {"temp_pressure_ratio", "speed_thrust_ratio", "degradation_index"}
    ]


def prepare_single_split(
    df: pd.DataFrame,
    reference_train_df: pd.DataFrame,
    sequence_length: int = DEFAULT_WINDOW_SIZE,
    informative_sensors: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, int]], list[str]]:
    sensor_columns = select_sensor_columns(reference_train_df, informative_sensors=informative_sensors)
    engineered_df = engineer_features(df, sensor_columns)
    engineered_columns = get_engineered_feature_columns(engineered_df, sensor_columns)
    normalized_df = normalize_per_unit(engineered_df, engineered_columns)
    X, y_rul, y_failure, metadata = create_sliding_windows(
        normalized_df,
        engineered_columns,
        sequence_length=sequence_length,
    )
    return X, y_rul, y_failure, metadata, engineered_columns


def normalize_per_unit(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    grouped = result.groupby("unit")[feature_columns]
    means = grouped.transform("mean")
    stds = grouped.transform(lambda column: column.std(ddof=0)) + 1e-6
    result[feature_columns] = (result[feature_columns] - means) / stds
    return result.reset_index(drop=True)


def create_sliding_windows(
    df: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int = DEFAULT_WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, int]]]:
    X_sequences: list[np.ndarray] = []
    y_rul: list[float] = []
    y_failure: list[int] = []
    metadata: list[dict[str, int]] = []

    for unit, unit_df in df.groupby("unit"):
        unit_df = unit_df.sort_values("cycle").reset_index(drop=True)
        if len(unit_df) < sequence_length:
            continue
        for end_index in range(sequence_length, len(unit_df) + 1):
            window = unit_df.iloc[end_index - sequence_length : end_index]
            target_row = unit_df.iloc[end_index - 1]
            X_sequences.append(window[feature_columns].to_numpy(dtype=np.float32))
            y_rul.append(float(target_row["rul"]))
            y_failure.append(int(target_row["failure_label"]))
            metadata.append({"unit": int(unit), "cycle": int(target_row["cycle"])})

    return (
        np.asarray(X_sequences, dtype=np.float32),
        np.asarray(y_rul, dtype=np.float32),
        np.asarray(y_failure, dtype=np.float32),
        metadata,
    )


def prepare_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sequence_length: int = DEFAULT_WINDOW_SIZE,
    informative_sensors: list[str] | None = None,
) -> PreparedDataset:
    sensor_columns = select_sensor_columns(train_df, informative_sensors=informative_sensors)

    train_features = engineer_features(train_df, sensor_columns)
    test_features = engineer_features(test_df, sensor_columns)

    engineered_columns = get_engineered_feature_columns(train_features, sensor_columns)

    train_normalized = normalize_per_unit(train_features, engineered_columns)
    test_normalized = normalize_per_unit(test_features, engineered_columns)

    X_train, y_train_rul, y_train_failure, train_meta = create_sliding_windows(
        train_normalized,
        engineered_columns,
        sequence_length=sequence_length,
    )
    X_test, y_test_rul, y_test_failure, test_meta = create_sliding_windows(
        test_normalized,
        engineered_columns,
        sequence_length=sequence_length,
    )

    return PreparedDataset(
        X_train=X_train,
        y_train_rul=y_train_rul,
        y_train_failure=y_train_failure,
        X_test=X_test,
        y_test_rul=y_test_rul,
        y_test_failure=y_test_failure,
        feature_columns=engineered_columns,
        metadata={
            "sensor_columns": sensor_columns,
            "sequence_length": sequence_length,
            "train_windows": len(train_meta),
            "test_windows": len(test_meta),
            "train_index": train_meta,
            "test_index": test_meta,
        },
    )
