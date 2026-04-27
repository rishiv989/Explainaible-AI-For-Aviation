from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_metadata, load_prepared_dataset, save_metadata
from src.config import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, PLOTS_DIR
from src.prediction_utils import (
    evaluate_predictions,
    optimize_classification_threshold,
    split_model_outputs,
)
from src.torch_model import (
    TorchModelAdapter,
    build_dual_output_lstm_torch,
    save_dual_output_artifact,
    train_dual_output_model_torch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AeroXAI FD002 dual-output LSTM.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--rul-loss-weight", type=float, default=0.5)
    parser.add_argument("--failure-loss-weight", type=float, default=1.0)
    parser.add_argument("--positive-class-weight", type=float, default=3.0)
    parser.add_argument("--target-transform", default="log1p", choices=["identity", "log1p"])
    parser.add_argument("--verbose", type=int, default=2)
    args = parser.parse_args()

    prepared = load_prepared_dataset()

    train_indices, val_indices = train_test_split(
        np.arange(len(prepared.X_train)),
        test_size=args.validation_split,
        random_state=42,
        stratify=prepared.y_train_failure.astype(int),
    )

    X_fit = prepared.X_train[train_indices]
    X_val = prepared.X_train[val_indices]
    y_fit_rul = prepared.y_train_rul[train_indices]
    y_val_rul = prepared.y_train_rul[val_indices]
    y_fit_failure = prepared.y_train_failure[train_indices]
    y_val_failure = prepared.y_train_failure[val_indices]

    if args.target_transform == "log1p":
        y_fit_rul_target = np.log1p(y_fit_rul)
        y_val_rul_target = np.log1p(y_val_rul)
    else:
        y_fit_rul_target = y_fit_rul
        y_val_rul_target = y_val_rul

    model = build_dual_output_lstm_torch(
        (prepared.X_train.shape[1], prepared.X_train.shape[2]),
        use_attention=True,
    )
    history = train_dual_output_model_torch(
        model,
        X_fit,
        y_fit_rul_target,
        y_fit_failure,
        validation_data=(X_val, [y_val_rul_target, y_val_failure]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=args.verbose,
        failure_positive_weight=args.positive_class_weight,
        rul_loss_weight=args.rul_loss_weight,
        failure_loss_weight=args.failure_loss_weight,
        regression_loss="huber",
    )

    inference_model = TorchModelAdapter(model, task="dual")

    val_predictions = inference_model.predict(X_val, verbose=0)
    y_val_pred_rul, y_val_pred_failure = split_model_outputs(val_predictions)
    optimal_threshold, threshold_metrics = optimize_classification_threshold(y_val_failure, y_val_pred_failure)

    predictions = inference_model.predict(prepared.X_test, verbose=0)
    y_pred_rul, y_pred_failure = split_model_outputs(predictions)
    if args.target_transform == "log1p":
        y_pred_rul = np.expm1(y_pred_rul)
    y_pred_rul = np.clip(y_pred_rul, 0.0, None)
    metrics = evaluate_predictions(
        prepared.y_test_rul,
        y_pred_rul,
        prepared.y_test_failure,
        y_pred_failure,
        threshold=optimal_threshold,
    )

    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_dual_output_artifact(
        model,
        DEFAULT_MODEL_PATH,
        (prepared.X_train.shape[1], prepared.X_train.shape[2]),
        use_attention=True,
    )

    existing_metadata = load_metadata(DEFAULT_METADATA_PATH) if DEFAULT_METADATA_PATH.exists() else {}
    updated_metadata = {
        **existing_metadata,
        "feature_columns": prepared.feature_columns,
        "prepared_metadata": prepared.metadata,
        "rul_target_transform": args.target_transform,
        "evaluation": metrics,
        "validation_threshold_metrics": threshold_metrics,
        "failure_threshold": optimal_threshold,
        "framework": "pytorch",
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        "model_path": str(DEFAULT_MODEL_PATH),
        "plots_dir": str(PLOTS_DIR),
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_split": args.validation_split,
            "rul_loss_weight": args.rul_loss_weight,
            "failure_loss_weight": args.failure_loss_weight,
            "positive_class_weight": args.positive_class_weight,
            "target_transform": args.target_transform,
        },
    }
    save_metadata(updated_metadata, DEFAULT_METADATA_PATH)

    print(json.dumps({"model_path": str(DEFAULT_MODEL_PATH), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
