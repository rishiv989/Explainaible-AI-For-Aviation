from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_prepared_dataset, save_metadata
from src.config import (
    DEFAULT_DIGITAL_TWIN_METADATA_PATH,
    DEFAULT_DIGITAL_TWIN_PATH,
    HEALTHY_RUL_THRESHOLD,
)
from src.torch_model import (
    build_sequence_autoencoder_torch,
    reconstruction_errors,
    save_digital_twin_artifact,
    train_sequence_autoencoder_torch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AeroXAI digital twin autoencoder.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-size", type=int, default=64)
    parser.add_argument("--healthy-rul-threshold", type=float, default=HEALTHY_RUL_THRESHOLD)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--verbose", type=int, default=2)
    args = parser.parse_args()

    prepared = load_prepared_dataset()
    healthy_mask = (prepared.y_train_failure < 0.5) & (prepared.y_train_rul >= args.healthy_rul_threshold)
    healthy_sequences = prepared.X_train[healthy_mask]
    if len(healthy_sequences) < 500:
        raise RuntimeError("Not enough healthy windows were found to train the digital twin.")

    fit_indices, val_indices = train_test_split(
        np.arange(len(healthy_sequences)),
        test_size=0.15,
        random_state=42,
    )
    X_fit = healthy_sequences[fit_indices]
    X_val = healthy_sequences[val_indices]

    model = build_sequence_autoencoder_torch(
        (healthy_sequences.shape[1], healthy_sequences.shape[2]),
        latent_size=args.latent_size,
    )
    history = train_sequence_autoencoder_torch(
        model,
        X_fit,
        validation_data=X_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )

    fit_errors = reconstruction_errors(model, X_fit, batch_size=args.batch_size)
    val_errors = reconstruction_errors(model, X_val, batch_size=args.batch_size)
    threshold = float(np.quantile(val_errors, args.threshold_quantile))

    DEFAULT_DIGITAL_TWIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_digital_twin_artifact(
        model,
        DEFAULT_DIGITAL_TWIN_PATH,
        (healthy_sequences.shape[1], healthy_sequences.shape[2]),
        latent_size=args.latent_size,
    )
    save_metadata(
        {
            "framework": "pytorch",
            "feature_columns": prepared.feature_columns,
            "model_path": str(DEFAULT_DIGITAL_TWIN_PATH),
            "healthy_window_count": int(len(healthy_sequences)),
            "healthy_rul_threshold": args.healthy_rul_threshold,
            "reconstruction_threshold": threshold,
            "fit_error_mean": float(np.mean(fit_errors)),
            "fit_error_std": float(np.std(fit_errors)),
            "validation_error_mean": float(np.mean(val_errors)),
            "validation_error_std": float(np.std(val_errors)),
            "training_config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "latent_size": args.latent_size,
                "threshold_quantile": args.threshold_quantile,
            },
            "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        },
        DEFAULT_DIGITAL_TWIN_METADATA_PATH,
    )

    print(
        json.dumps(
            {
                "model_path": str(DEFAULT_DIGITAL_TWIN_PATH),
                "healthy_window_count": int(len(healthy_sequences)),
                "reconstruction_threshold": threshold,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
