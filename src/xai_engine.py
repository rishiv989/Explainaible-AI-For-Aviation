from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import PLOTS_DIR
from src.prediction_utils import split_model_outputs


def _require_library(import_name: str):
    try:
        return __import__(import_name, fromlist=["_placeholder"])
    except ImportError as exc:
        raise ImportError(f"{import_name} is required for this explainability function.") from exc


def _aggregate_sequence_scores(values: np.ndarray, feature_names: list[str]) -> list[dict[str, float]]:
    array = np.asarray(values)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3:
        scores = np.mean(np.abs(array), axis=0)
    elif array.ndim == 2:
        scores = np.abs(array)
    else:
        scores = array
    flat_scores = np.asarray(scores).mean(axis=0).reshape(-1)
    ranked = sorted(
        ({"feature": feature, "importance": float(score)} for feature, score in zip(feature_names, flat_scores)),
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def shap_explain_sequence_model(
    model,
    background_data: np.ndarray,
    samples: np.ndarray,
    feature_names: list[str],
    max_background: int = 64,
    max_samples: int = 32,
) -> dict[str, Any]:
    shap = _require_library("shap")

    background = background_data[:max_background]
    query_samples = samples[:max_samples]
    if getattr(model, "framework", None) == "torch":
        import torch
        from torch import nn

        class FailureProbabilityWrapper(nn.Module):
            def __init__(self, wrapped_model) -> None:
                super().__init__()
                self.wrapped_model = wrapped_model

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                _, failure_logits = self.wrapped_model(inputs)
                return torch.sigmoid(failure_logits).unsqueeze(-1)

        wrapped_model = FailureProbabilityWrapper(model.model).to(model.device)
        original_training_state = wrapped_model.training
        wrapped_model.train()
        background_tensor = torch.tensor(background, dtype=torch.float32, device=model.device)
        query_tensor = torch.tensor(query_samples, dtype=torch.float32, device=model.device)
        try:
            with torch.backends.cudnn.flags(enabled=False):
                explainer = shap.GradientExplainer(wrapped_model, background_tensor)
                shap_values = explainer.shap_values(query_tensor)
        finally:
            wrapped_model.train(original_training_state)
    else:
        raise ValueError("The explainability pipeline expects a PyTorch model adapter.")

    values = shap_values[-1] if isinstance(shap_values, list) else shap_values
    return {
        "raw_values": shap_values,
        "top_features": _aggregate_sequence_scores(np.asarray(values), feature_names)[:10],
    }


def save_shap_summary_plot(
    shap_values: Any,
    samples: np.ndarray,
    feature_names: list[str],
    destination: str | Path | None = None,
) -> str:
    shap = _require_library("shap")
    plt = _require_library("matplotlib.pyplot")
    destination = Path(destination or PLOTS_DIR / "shap_summary.png")

    values = shap_values[-1] if isinstance(shap_values, list) else shap_values
    flattened_values = np.asarray(values).reshape(-1, len(feature_names))
    flattened_samples = np.asarray(samples).reshape(-1, len(feature_names))

    plt.figure(figsize=(12, 8))
    shap.summary_plot(flattened_values, flattened_samples, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(destination, dpi=200)
    plt.close()
    return str(destination)


def lime_explain_sample(
    model,
    background_sequences: np.ndarray,
    sample_sequence: np.ndarray,
    feature_names: list[str],
    num_features: int = 10,
) -> dict[str, Any]:
    lime_module = _require_library("lime.lime_tabular")
    LimeTabularExplainer = lime_module.LimeTabularExplainer

    sequence_length, feature_count = sample_sequence.shape
    flattened_background = background_sequences.reshape(background_sequences.shape[0], -1)
    flattened_sample = sample_sequence.reshape(-1)

    expanded_feature_names = [
        f"t{time_step + 1}_{feature_names[feature_idx]}"
        for time_step in range(sequence_length)
        for feature_idx in range(feature_count)
    ]

    def predict_fn(flattened_batch: np.ndarray) -> np.ndarray:
        batch = flattened_batch.reshape(-1, sequence_length, feature_count)
        _, failure_pred = split_model_outputs(model.predict(batch, verbose=0))
        return np.column_stack([1.0 - failure_pred, failure_pred])

    explainer = LimeTabularExplainer(
        flattened_background,
        feature_names=expanded_feature_names,
        class_names=["safe", "failure"],
        discretize_continuous=True,
    )
    explanation = explainer.explain_instance(flattened_sample, predict_fn, num_features=num_features)
    return {"as_list": explanation.as_list(), "score": float(explanation.score)}


def extract_attention_weights(model, sample_batch: np.ndarray) -> np.ndarray:
    if getattr(model, "framework", None) != "torch":
        raise ValueError("Attention extraction expects a PyTorch model adapter.")
    return np.asarray(model.get_attention_weights(sample_batch))


def save_attention_heatmap(attention_weights: np.ndarray, destination: str | Path | None = None) -> str:
    plt = _require_library("matplotlib.pyplot")
    sns = _require_library("seaborn")
    destination = Path(destination or PLOTS_DIR / "attention_heatmap.png")

    heatmap = np.squeeze(attention_weights, axis=-1)
    plt.figure(figsize=(10, 4))
    sns.heatmap(heatmap, cmap="magma", cbar=True)
    plt.xlabel("Time Step")
    plt.ylabel("Sample")
    plt.tight_layout()
    plt.savefig(destination, dpi=200)
    plt.close()
    return str(destination)
