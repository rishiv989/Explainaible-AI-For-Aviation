from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as sk_metrics


def split_model_outputs(predictions: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(predictions, dict):
        rul_pred = np.asarray(predictions["rul_output"]).reshape(-1)
        failure_pred = np.asarray(predictions["failure_output"]).reshape(-1)
    elif isinstance(predictions, (list, tuple)) and len(predictions) == 2:
        rul_pred = np.asarray(predictions[0]).reshape(-1)
        failure_pred = np.asarray(predictions[1]).reshape(-1)
    else:
        raise ValueError("Model prediction output format is not supported.")
    return rul_pred, failure_pred


def evaluate_predictions(
    y_true_rul: np.ndarray,
    y_pred_rul: np.ndarray,
    y_true_failure: np.ndarray,
    y_pred_failure: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    binary_pred = (y_pred_failure >= threshold).astype(int)
    scores = {
        "rmse": float(np.sqrt(sk_metrics.mean_squared_error(y_true_rul, y_pred_rul))),
        "accuracy": float(sk_metrics.accuracy_score(y_true_failure, binary_pred)),
        "precision": float(sk_metrics.precision_score(y_true_failure, binary_pred, zero_division=0)),
        "recall": float(sk_metrics.recall_score(y_true_failure, binary_pred, zero_division=0)),
        "f1": float(sk_metrics.f1_score(y_true_failure, binary_pred, zero_division=0)),
    }
    try:
        scores["auc_roc"] = float(sk_metrics.roc_auc_score(y_true_failure, y_pred_failure))
    except ValueError:
        scores["auc_roc"] = 0.0
    scores["threshold"] = float(threshold)
    return scores


def optimize_classification_threshold(
    y_true_failure: np.ndarray,
    y_pred_failure: np.ndarray,
) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = sk_metrics.precision_recall_curve(y_true_failure, y_pred_failure)
    if len(thresholds) == 0:
        return 0.5, {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    f1_scores = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
    best_index = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_index])
    return best_threshold, {
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_scores[best_index]),
    }
