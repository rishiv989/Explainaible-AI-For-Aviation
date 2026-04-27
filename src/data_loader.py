from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CMAPSS_COLUMN_NAMES, FAILURE_THRESHOLD, cmapss_paths


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    train_summary: dict[str, Any]
    test_summary: dict[str, Any]
    subset: str | None = None


def load_cmapss_split(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(CMAPSS_COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(CMAPSS_COLUMN_NAMES)} columns in {path.name}, got {df.shape[1]}."
        )
    df.columns = CMAPSS_COLUMN_NAMES
    return df


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    max_cycle = result.groupby("unit")["cycle"].transform("max")
    result["rul"] = max_cycle - result["cycle"]
    return result


def load_rul_targets(path: str | Path) -> pd.Series:
    path = Path(path)
    rul_df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    rul_df = rul_df.dropna(axis=1, how="all")
    if rul_df.shape[1] != 1:
        raise ValueError(f"Expected a single-column RUL file at {path}.")
    rul_series = rul_df.iloc[:, 0]
    rul_series.index = range(1, len(rul_series) + 1)
    return rul_series


def compute_test_rul(df: pd.DataFrame, rul_targets: pd.Series) -> pd.DataFrame:
    result = df.copy()
    final_cycles = result.groupby("unit")["cycle"].transform("max")
    extra_rul = result["unit"].map(rul_targets)
    if extra_rul.isna().any():
        missing_units = sorted(result.loc[extra_rul.isna(), "unit"].unique().tolist())
        raise ValueError(f"Missing RUL targets for units: {missing_units}")
    result["rul"] = (final_cycles + extra_rul) - result["cycle"]
    return result


def add_failure_label(df: pd.DataFrame, threshold: int = FAILURE_THRESHOLD) -> pd.DataFrame:
    result = df.copy()
    if "rul" not in result.columns:
        result = compute_rul(result)
    result["failure_label"] = (result["rul"] <= threshold).astype(int)
    return result


def summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    sensor_columns = [column for column in df.columns if column.startswith("s")]
    return {
        "rows": int(len(df)),
        "units": int(df["unit"].nunique()),
        "max_cycle": int(df["cycle"].max()),
        "failure_rate": float(df["failure_label"].mean()) if "failure_label" in df else None,
        "sensor_means": df[sensor_columns].mean().round(4).to_dict(),
    }


def load_cmapss_dataset(
    train_path: str | Path,
    test_path: str | Path,
    test_rul_path: str | Path | None = None,
    failure_threshold: int = FAILURE_THRESHOLD,
    subset: str | None = None,
) -> DatasetBundle:
    train = add_failure_label(load_cmapss_split(train_path), threshold=failure_threshold)
    test_raw = load_cmapss_split(test_path)
    if test_rul_path is not None:
        test = add_failure_label(
            compute_test_rul(test_raw, load_rul_targets(test_rul_path)),
            threshold=failure_threshold,
        )
    else:
        test = add_failure_label(test_raw, threshold=failure_threshold)
    return DatasetBundle(
        train=train,
        test=test,
        train_summary=summarize_split(train),
        test_summary=summarize_split(test),
        subset=subset,
    )


def load_default_cmapss_dataset(
    subset: str = "FD002",
    failure_threshold: int = FAILURE_THRESHOLD,
) -> DatasetBundle:
    paths = cmapss_paths(subset)
    return load_cmapss_dataset(
        train_path=paths["train"],
        test_path=paths["test"],
        test_rul_path=paths["rul"],
        failure_threshold=failure_threshold,
        subset=subset.upper(),
    )
