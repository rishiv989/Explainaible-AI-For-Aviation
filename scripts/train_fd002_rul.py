from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_prepared_dataset, save_metadata
from src.config import DEFAULT_RUL_METADATA_PATH, DEFAULT_RUL_MODEL_PATH
from src.config import INFORMATIVE_SENSORS
from src.rul_utils import apply_linear_calibration, final_window_indices
from src.torch_model import (
    TorchModelAdapter,
    build_rul_regressor_torch,
    save_rul_artifact,
    train_rul_regressor_torch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a dedicated AeroXAI RUL regressor on FD002.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--target-cap", type=float, default=125.0)
    parser.add_argument("--target-transform", choices=["identity", "log1p"], default="log1p")
    parser.add_argument("--architecture", choices=["cnn_lstm", "lstm"], default="cnn_lstm")
    parser.add_argument("--sensor-only", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--verbose", type=int, default=2)
    args = parser.parse_args()

    prepared = load_prepared_dataset()
    feature_columns = prepared.feature_columns
    if args.sensor_only:
        feature_indices = [index for index, name in enumerate(feature_columns) if name in INFORMATIVE_SENSORS]
        X_train = prepared.X_train[:, :, feature_indices]
        X_test = prepared.X_test[:, :, feature_indices]
        used_feature_columns = [feature_columns[index] for index in feature_indices]
    else:
        X_train = prepared.X_train
        X_test = prepared.X_test
        used_feature_columns = feature_columns

    train_indices, val_indices = train_test_split(
        np.arange(len(X_train)),
        test_size=args.validation_split,
        random_state=42,
    )

    X_fit = X_train[train_indices]
    X_val = X_train[val_indices]

    y_fit_rul = prepared.y_train_rul[train_indices].astype(np.float32)
    y_val_rul = prepared.y_train_rul[val_indices].astype(np.float32)
    y_test_rul = prepared.y_test_rul.astype(np.float32)

    if args.target_cap > 0:
        y_fit_rul = np.minimum(y_fit_rul, args.target_cap)
        y_val_rul = np.minimum(y_val_rul, args.target_cap)

    if args.target_transform == "log1p":
        y_fit_target = np.log1p(y_fit_rul)
        y_val_target = np.log1p(y_val_rul)
    else:
        y_fit_target = y_fit_rul
        y_val_target = y_val_rul

    model = build_rul_regressor_torch(
        (X_train.shape[1], X_train.shape[2]),
        architecture=args.architecture,
    )
    history = train_rul_regressor_torch(
        model,
        X_fit,
        y_fit_target,
        validation_data=(X_val, y_val_target),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )

    inference_model = TorchModelAdapter(model, task="rul")

    y_pred_rul = np.asarray(inference_model.predict(X_test, verbose=0)).reshape(-1)
    if args.target_transform == "log1p":
        y_pred_rul = np.expm1(y_pred_rul)
    if args.target_cap > 0:
        y_pred_rul = np.clip(y_pred_rul, 0.0, args.target_cap)
    else:
        y_pred_rul = np.clip(y_pred_rul, 0.0, None)

    val_pred_rul = np.asarray(inference_model.predict(X_val, verbose=0)).reshape(-1)
    if args.target_transform == "log1p":
        val_pred_rul = np.expm1(val_pred_rul)
    if args.target_cap > 0:
        val_pred_rul = np.minimum(val_pred_rul, args.target_cap)
    val_pred_rul = np.clip(val_pred_rul, 0.0, None)

    val_index_metadata = [prepared.metadata["train_index"][i] for i in val_indices]
    val_final_idx = final_window_indices(val_index_metadata)
    test_final_idx = final_window_indices(prepared.metadata["test_index"])
    val_final_pred = val_pred_rul[val_final_idx]
    val_final_true = y_val_rul[val_final_idx]
    test_final_pred = y_pred_rul[test_final_idx]
    test_final_true = y_test_rul[test_final_idx]

    calibration = None
    adjusted_test_final_pred = test_final_pred.copy()
    adjusted_test_all_pred = y_pred_rul.copy()
    if args.calibrate:
        reg = LinearRegression().fit(val_final_pred.reshape(-1, 1), val_final_true)
        coefficient = float(reg.coef_[0])
        intercept = float(reg.intercept_)
        calibration = {"coefficient": coefficient, "intercept": intercept}
        adjusted_test_final_pred = np.clip(
            apply_linear_calibration(test_final_pred, coefficient, intercept),
            0.0,
            None,
        )
        adjusted_test_all_pred = np.clip(
            apply_linear_calibration(y_pred_rul, coefficient, intercept),
            0.0,
            None,
        )

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test_rul, y_pred_rul))),
        "mae": float(mean_absolute_error(y_test_rul, y_pred_rul)),
        "rmse_capped_reference": float(
            np.sqrt(mean_squared_error(np.minimum(y_test_rul, args.target_cap), y_pred_rul))
        ) if args.target_cap > 0 else float(np.sqrt(mean_squared_error(y_test_rul, y_pred_rul))),
        "final_window_rmse": float(np.sqrt(mean_squared_error(test_final_true, test_final_pred))),
        "final_window_mae": float(mean_absolute_error(test_final_true, test_final_pred)),
        "adjusted_final_window_rmse": float(np.sqrt(mean_squared_error(test_final_true, adjusted_test_final_pred))),
        "adjusted_rmse": float(np.sqrt(mean_squared_error(y_test_rul, adjusted_test_all_pred))),
    }

    DEFAULT_RUL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_rul_artifact(
        model,
        DEFAULT_RUL_MODEL_PATH,
        (X_train.shape[1], X_train.shape[2]),
        architecture=args.architecture,
    )
    save_metadata(
        {
            "feature_columns": used_feature_columns,
            "prepared_metadata": prepared.metadata,
            "evaluation": metrics,
            "framework": "pytorch",
            "target_cap": args.target_cap,
            "target_transform": args.target_transform,
            "architecture": args.architecture,
            "sensor_only": args.sensor_only,
            "calibration": calibration,
            "history": {key: [float(value) for value in values] for key, values in history.history.items()},
            "model_path": str(DEFAULT_RUL_MODEL_PATH),
            "training_config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "validation_split": args.validation_split,
                "target_cap": args.target_cap,
                "target_transform": args.target_transform,
                "architecture": args.architecture,
                "sensor_only": args.sensor_only,
                "calibrate": args.calibrate,
            },
        },
        DEFAULT_RUL_METADATA_PATH,
    )

    print(
        json.dumps(
            {
                "model_path": str(DEFAULT_RUL_MODEL_PATH),
                "metrics": metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
