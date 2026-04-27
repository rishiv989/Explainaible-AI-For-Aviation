from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import COUNTERFACTUAL_DELTAS
from src.prediction_utils import split_model_outputs


def _predict_failure_probability(model, sequence_batch: np.ndarray) -> np.ndarray:
    _, failure_pred = split_model_outputs(model.predict(sequence_batch, verbose=0))
    return failure_pred


def find_counterfactual(
    model,
    sample_sequence: np.ndarray,
    feature_names: list[str],
    deltas: tuple[float, ...] = COUNTERFACTUAL_DELTAS,
    threshold: float = 0.5,
) -> dict[str, Any]:
    baseline_probability = float(_predict_failure_probability(model, sample_sequence[None, ...])[0])
    best_result: dict[str, Any] | None = None

    for feature_index, feature_name in enumerate(feature_names):
        for delta in deltas:
            perturbed = sample_sequence.copy()
            perturbed[:, feature_index] = perturbed[:, feature_index] * (1.0 + delta)
            new_probability = float(_predict_failure_probability(model, perturbed[None, ...])[0])
            if new_probability < threshold:
                candidate = {
                    "feature": feature_name,
                    "delta": delta,
                    "baseline_probability": baseline_probability,
                    "new_probability": new_probability,
                    "message": (
                        f"If {feature_name} changed by {delta * 100:.1f}%, "
                        f"the failure probability would fall from {baseline_probability:.2f} to {new_probability:.2f}."
                    ),
                }
                if best_result is None or abs(delta) < abs(best_result["delta"]):
                    best_result = candidate

    if best_result is None:
        return {
            "feature": None,
            "delta": None,
            "baseline_probability": baseline_probability,
            "new_probability": baseline_probability,
            "message": "No tested feature perturbation flipped the prediction below the safety threshold.",
        }
    return best_result


def _require_pgmpy():
    try:
        from pgmpy.estimators import BayesianEstimator
        from pgmpy.inference import VariableElimination
        try:
            from pgmpy.models import DiscreteBayesianNetwork as BayesianModel
        except ImportError:
            from pgmpy.models import BayesianNetwork as BayesianModel
    except ImportError as exc:
        raise ImportError("pgmpy is required for Bayesian causal modeling.") from exc
    return BayesianModel, BayesianEstimator, VariableElimination


def build_causal_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    engineered = pd.DataFrame(index=df.index)
    engineered["ThermalStress"] = pd.qcut(df[["s4", "s9", "s15"]].mean(axis=1), q=3, labels=["low", "normal", "high"])
    engineered["HydraulicPressure"] = pd.qcut(df[["s7", "s8", "s11"]].mean(axis=1), q=3, labels=["low", "normal", "high"])
    engineered["PumpVibration"] = pd.qcut(df[["s12", "s13", "s20"]].mean(axis=1), q=3, labels=["low", "normal", "high"])
    engineered["BrakeResponse"] = pd.qcut(df[["s14", "s21"]].mean(axis=1), q=2, labels=["normal", "degraded"])
    engineered["Failure"] = df["failure_label"].map({0: "no", 1: "yes"})
    return engineered.astype(str)


def build_bayesian_network(df: pd.DataFrame):
    BayesianModel, BayesianEstimator, _ = _require_pgmpy()
    model = BayesianModel(
        [
            ("ThermalStress", "HydraulicPressure"),
            ("HydraulicPressure", "PumpVibration"),
            ("HydraulicPressure", "BrakeResponse"),
            ("PumpVibration", "Failure"),
            ("BrakeResponse", "Failure"),
        ]
    )
    model.fit(build_causal_dataframe(df), estimator=BayesianEstimator, prior_type="BDeu")
    return model


def query_failure_probability(bayesian_model, evidence: dict[str, str] | None = None) -> dict[str, float]:
    _, _, VariableElimination = _require_pgmpy()
    inference = VariableElimination(bayesian_model)
    query = inference.query(variables=["Failure"], evidence=evidence or {})
    states = list(query.state_names["Failure"])
    return {state: float(probability) for state, probability in zip(states, query.values)}
