from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import load_metadata
from src.business import calculate_maintenance_costs
from src.causal_engine import find_counterfactual
from src.config import (
    DEFAULT_DIGITAL_TWIN_METADATA_PATH,
    DEFAULT_DIGITAL_TWIN_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_RUL_METADATA_PATH,
    DEFAULT_RUL_MODEL_PATH,
    INFORMATIVE_SENSORS,
)
from src.decision_support import generate_audit_trail, recommend_action
from src.explanation_generator import generate_explanation
from src.propagation import active_propagation_nodes, build_propagation_graph, graph_to_payload
from src.rul_utils import apply_linear_calibration
from src.torch_model import (
    get_torch_device,
    load_torch_digital_twin_model,
    load_torch_dual_output_model,
    load_torch_rul_model,
)


@dataclass
class InferenceResult:
    rul_prediction: float
    risk_score: float
    top_features: list[dict[str, float]]


class AeroXAIPipeline:
    def __init__(
        self,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        feature_names: list[str] | None = None,
        metadata_path: str | Path | None = DEFAULT_METADATA_PATH,
        rul_model_path: str | Path | None = DEFAULT_RUL_MODEL_PATH,
        rul_metadata_path: str | Path | None = DEFAULT_RUL_METADATA_PATH,
        digital_twin_path: str | Path | None = DEFAULT_DIGITAL_TWIN_PATH,
        digital_twin_metadata_path: str | Path | None = DEFAULT_DIGITAL_TWIN_METADATA_PATH,
    ) -> None:
        self.feature_names = feature_names or INFORMATIVE_SENSORS
        self.dual_feature_names = feature_names or INFORMATIVE_SENSORS
        self.rul_feature_names = feature_names or INFORMATIVE_SENSORS
        self.model = None
        self.rul_model = None
        self.digital_twin = None
        self.metadata: dict[str, Any] = {}
        self.rul_metadata: dict[str, Any] = {}
        self.digital_twin_metadata: dict[str, Any] = {}
        if metadata_path is not None:
            self.load_metadata(metadata_path)
        if rul_metadata_path is not None:
            self.load_rul_metadata(rul_metadata_path)
        if digital_twin_metadata_path is not None:
            self.load_digital_twin_metadata(digital_twin_metadata_path)
        if model_path is not None:
            self.load_model(model_path)
        if rul_model_path is not None:
            self.load_rul_model(rul_model_path)
        if digital_twin_path is not None:
            self.load_digital_twin(digital_twin_path)

    def load_metadata(self, metadata_path: str | Path) -> None:
        metadata_path = Path(metadata_path)
        if not metadata_path.exists():
            return
        metadata = load_metadata(metadata_path)
        self.metadata = metadata
        feature_columns = metadata.get("feature_columns")
        if feature_columns:
            self.dual_feature_names = feature_columns
            self.feature_names = feature_columns

    def load_rul_metadata(self, metadata_path: str | Path) -> None:
        metadata_path = Path(metadata_path)
        if not metadata_path.exists():
            return
        self.rul_metadata = load_metadata(metadata_path)
        feature_columns = self.rul_metadata.get("feature_columns")
        if feature_columns:
            self.rul_feature_names = feature_columns

    def load_digital_twin_metadata(self, metadata_path: str | Path) -> None:
        metadata_path = Path(metadata_path)
        if not metadata_path.exists():
            return
        self.digital_twin_metadata = load_metadata(metadata_path)

    def load_model(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            return
        self.model = load_torch_dual_output_model(model_path)

    def load_rul_model(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            return
        self.rul_model = load_torch_rul_model(model_path)

    def load_digital_twin(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            return
        self.digital_twin = load_torch_digital_twin_model(model_path)

    def _heuristic_inference(self, sequence: np.ndarray) -> InferenceResult:
        latest = sequence[-1]
        baseline = sequence.mean(axis=0)
        dispersion = sequence.std(axis=0) + 1e-6
        deviations = np.abs((latest - baseline) / dispersion)
        names = self.dual_feature_names if len(self.dual_feature_names) == len(deviations) else self.feature_names
        ranked = sorted(
            ({"feature": feature, "importance": float(score)} for feature, score in zip(names, deviations)),
            key=lambda item: item["importance"],
            reverse=True,
        )
        risk_score = float(np.clip(1.0 / (1.0 + np.exp(-(deviations.mean() - 1.25))), 0.0, 1.0))
        rul_prediction = float(max(5.0, 120.0 * (1.0 - risk_score)))
        return InferenceResult(rul_prediction=rul_prediction, risk_score=risk_score, top_features=ranked[:10])

    def digital_twin_assessment(self, sequence: np.ndarray) -> dict[str, Any]:
        sequence = np.asarray(sequence, dtype=np.float32)
        if self.digital_twin is None:
            return {
                "anomaly_score": 0.0,
                "anomaly_probability": 0.0,
                "threshold": float(self.digital_twin_metadata.get("reconstruction_threshold", 0.0) or 0.0),
                "status": "Digital twin unavailable",
                "triggered": False,
            }

        import torch

        device = get_torch_device()
        self.digital_twin.to(device)
        self.digital_twin.eval()
        with torch.no_grad():
            batch = torch.tensor(sequence[None, ...], dtype=torch.float32, device=device)
            reconstructed = self.digital_twin(batch)
            error = float(torch.mean((reconstructed - batch) ** 2).detach().cpu().item())

        threshold = float(self.digital_twin_metadata.get("reconstruction_threshold", 0.0) or 0.0)
        mean_error = float(self.digital_twin_metadata.get("validation_error_mean", threshold or 1e-6) or 1e-6)
        std_error = float(self.digital_twin_metadata.get("validation_error_std", 1e-6) or 1e-6)
        z_score = max(0.0, (error - mean_error) / max(std_error, 1e-6))
        anomaly_probability = float(np.clip(1.0 / (1.0 + np.exp(-(z_score - 2.0))), 0.0, 1.0))
        triggered = bool(threshold and error >= threshold)

        if triggered:
            status = "Novel behaviour detected"
        elif anomaly_probability > 0.45:
            status = "Unusual but below hard alarm"
        else:
            status = "Twin matched healthy behaviour"

        return {
            "anomaly_score": error,
            "anomaly_probability": anomaly_probability,
            "threshold": threshold,
            "status": status,
            "triggered": triggered,
        }

    def feature_names_for_sequence(self, sequence: np.ndarray) -> list[str]:
        feature_count = int(np.asarray(sequence).shape[1])
        if len(self.dual_feature_names) == feature_count:
            return list(self.dual_feature_names)
        if len(self.rul_feature_names) == feature_count:
            return list(self.rul_feature_names)
        return list(self.feature_names[:feature_count])

    def _dual_model_rul_rmse(self) -> float:
        evaluation = self.metadata.get("evaluation", {})
        return float(
            evaluation.get(
                "final_window_rmse",
                evaluation.get("rmse", float("inf")),
            )
        )

    def _dedicated_rul_rmse(self) -> float:
        evaluation = self.rul_metadata.get("evaluation", {})
        adjusted = evaluation.get("adjusted_final_window_rmse")
        base = evaluation.get("final_window_rmse", evaluation.get("rmse", float("inf")))
        best = min(
            float(base),
            float(adjusted) if adjusted is not None else float("inf"),
        )
        return float(
            best
        )

    def _dual_model_predict(self, sequence: np.ndarray) -> tuple[float, float]:
        if self.model is None:
            raise ValueError("Dual-output model is not loaded.")
        rul_array, failure_array = self.model.predict(sequence[None, ...], verbose=0)
        dual_rul_prediction = float(np.asarray(rul_array).reshape(-1)[0])
        transform = self.metadata.get("rul_target_transform", "identity")
        if transform == "log1p":
            dual_rul_prediction = float(np.expm1(dual_rul_prediction))
        rul_scale = float(self.metadata.get("rul_scale", 1.0) or 1.0)
        dual_rul_prediction *= rul_scale
        risk_score = float(np.asarray(failure_array).reshape(-1)[0])
        return dual_rul_prediction, risk_score

    def _dedicated_rul_predict(self, sequence: np.ndarray) -> float:
        if self.rul_model is None:
            raise ValueError("Dedicated RUL model is not loaded.")
        dedicated_rul = float(np.asarray(self.rul_model.predict(sequence[None, ...], verbose=0)).reshape(-1)[0])

        transform = self.rul_metadata.get("target_transform", "identity")
        if transform == "log1p":
            dedicated_rul = float(np.expm1(dedicated_rul))
        calibration = self.rul_metadata.get("calibration")
        evaluation = self.rul_metadata.get("evaluation", {})
        adjusted_better = (
            calibration is not None
            and evaluation.get("adjusted_final_window_rmse") is not None
            and float(evaluation["adjusted_final_window_rmse"]) < float(evaluation.get("final_window_rmse", float("inf")))
        )
        if adjusted_better and calibration:
            dedicated_rul = float(
                apply_linear_calibration(
                    np.array([dedicated_rul], dtype=np.float32),
                    calibration["coefficient"],
                    calibration["intercept"],
                )[0]
            )
        elif self.rul_metadata.get("target_cap") is not None:
            dedicated_rul = float(min(dedicated_rul, self.rul_metadata["target_cap"]))
        return dedicated_rul

    def predict(self, sequence: np.ndarray) -> InferenceResult:
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2:
            raise ValueError("Expected a single sequence with shape (timesteps, features).")
        if self.model is None and self.rul_model is None:
            return self._heuristic_inference(sequence)

        heuristic = self._heuristic_inference(sequence)
        rul_prediction = heuristic.rul_prediction
        risk_score = heuristic.risk_score

        if self.model is not None:
            dual_rul_prediction, risk_score = self._dual_model_predict(sequence)
            rul_prediction = max(0.0, dual_rul_prediction)

        if self.rul_model is not None and self._dedicated_rul_rmse() < self._dual_model_rul_rmse():
            dedicated_rul = self._dedicated_rul_predict(sequence)
            rul_prediction = max(0.0, dedicated_rul)

        return InferenceResult(
            rul_prediction=rul_prediction,
            risk_score=risk_score,
            top_features=heuristic.top_features,
        )

    def estimate_uncertainty(self, sequence: np.ndarray, samples: int = 20) -> dict[str, Any]:
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2:
            prediction = self.predict(sequence)
            return {
                "risk_std": 0.05,
                "risk_p10": max(0.0, prediction.risk_score - 0.08),
                "risk_p90": min(1.0, prediction.risk_score + 0.08),
                "rul_std": max(3.0, prediction.rul_prediction * 0.08),
                "rul_p10": max(0.0, prediction.rul_prediction * 0.85),
                "rul_p90": prediction.rul_prediction * 1.15,
                "samples": samples,
            }

        risk_samples: list[float] = []
        rul_samples: list[float] = []
        dual_samples = self.model.stochastic_predict(sequence[None, ...], samples=samples)
        risk_samples = dual_samples["failure"][:, 0].tolist()
        use_dedicated_rul = self.rul_model is not None and self._dedicated_rul_rmse() < self._dual_model_rul_rmse()

        if not use_dedicated_rul:
            dual_rul = np.asarray(dual_samples["rul"][:, 0], dtype=np.float32)
            if self.metadata.get("rul_target_transform", "identity") == "log1p":
                dual_rul = np.expm1(dual_rul)
            dual_rul *= float(self.metadata.get("rul_scale", 1.0) or 1.0)
            rul_samples = np.clip(dual_rul, 0.0, None).tolist()

        if use_dedicated_rul and self.rul_model is not None:
            dedicated_samples = self.rul_model.stochastic_predict(sequence[None, ...], samples=samples)
            dedicated_rul = np.asarray(dedicated_samples["rul"][:, 0], dtype=np.float32)
            if self.rul_metadata.get("target_transform", "identity") == "log1p":
                dedicated_rul = np.expm1(dedicated_rul)
            calibration = self.rul_metadata.get("calibration")
            evaluation = self.rul_metadata.get("evaluation", {})
            adjusted_better = (
                calibration is not None
                and evaluation.get("adjusted_final_window_rmse") is not None
                and float(evaluation["adjusted_final_window_rmse"]) < float(evaluation.get("final_window_rmse", float("inf")))
            )
            if adjusted_better and calibration:
                dedicated_rul = apply_linear_calibration(
                    dedicated_rul,
                    calibration["coefficient"],
                    calibration["intercept"],
                )
            elif self.rul_metadata.get("target_cap") is not None:
                dedicated_rul = np.minimum(dedicated_rul, self.rul_metadata["target_cap"])
            rul_samples = np.clip(dedicated_rul, 0.0, None).tolist()

        if not risk_samples:
            prediction = self.predict(sequence)
            risk_samples = [prediction.risk_score] * samples
        if not rul_samples:
            prediction = self.predict(sequence)
            rul_samples = [prediction.rul_prediction] * samples

        risk_array = np.asarray(risk_samples, dtype=np.float32)
        rul_array = np.asarray(rul_samples, dtype=np.float32)
        return {
            "risk_std": float(np.std(risk_array)),
            "risk_p10": float(np.percentile(risk_array, 10)),
            "risk_p90": float(np.percentile(risk_array, 90)),
            "rul_std": float(np.std(rul_array)),
            "rul_p10": float(np.percentile(rul_array, 10)),
            "rul_p90": float(np.percentile(rul_array, 90)),
            "samples": samples,
        }

    def make_counterfactual_message(self, result: InferenceResult) -> str:
        if not result.top_features:
            return "No counterfactual mitigation signal was available."
        primary = result.top_features[0]["feature"]
        return f"If {primary} were reduced by roughly 10%, the system would expect lower failure pressure in the next window."

    def counterfactual_for_sequence(self, sequence: np.ndarray, result: InferenceResult) -> dict[str, Any]:
        if self.model is None:
            return {"message": self.make_counterfactual_message(result)}
        try:
            feature_names = self.dual_feature_names if len(self.dual_feature_names) == sequence.shape[1] else self.feature_names
            return find_counterfactual(self.model, sequence, feature_names)
        except Exception:
            return {"message": self.make_counterfactual_message(result)}

    def propagation_from_top_features(self, result: InferenceResult) -> dict[str, Any]:
        subsystem_scores = {
            "Thermal": min(1.0, result.risk_score + 0.10),
            "Hydraulic": min(1.0, result.risk_score * 0.9),
            "Compressor": min(1.0, result.risk_score * 0.85),
            "Turbine": min(1.0, result.risk_score * 0.8),
            "Brake": min(1.0, result.risk_score * 0.75),
            "LandingGear": min(1.0, result.risk_score * 0.7),
            "Exhaust": min(1.0, result.risk_score * 0.78),
        }
        graph = build_propagation_graph(subsystem_scores)
        active_nodes = active_propagation_nodes(graph)
        return {"graph": graph_to_payload(graph), "active_nodes": active_nodes}

    def decision_package(self, sequence: np.ndarray, role: str, skip_llm: bool = False) -> dict[str, Any]:
        inference = self.predict(sequence)
        digital_twin = self.digital_twin_assessment(sequence)
        propagation = self.propagation_from_top_features(inference)
        decision = recommend_action(inference.risk_score, len(propagation["active_nodes"]))
        cost_assessment = calculate_maintenance_costs(
            risk_score=inference.risk_score,
            anomaly_score=float(digital_twin["anomaly_score"]),
            anomaly_probability=float(digital_twin["anomaly_probability"]),
            rul_prediction=inference.rul_prediction,
        )
        counterfactual = self.counterfactual_for_sequence(sequence, inference)
        uncertainty = self.estimate_uncertainty(sequence)
        counterfactual_text = counterfactual.get("message", self.make_counterfactual_message(inference))
        
        if skip_llm:
            explanation = "AI Summary paused during live stream. To generate a full AI report, hit STOP."
        else:
            try:
                explanation = generate_explanation(
                    risk_score=inference.risk_score,
                    top_features=inference.top_features,
                    role=role,
                    counterfactual=counterfactual_text,
                    digital_twin_status=digital_twin["status"],
                    cost_summary=cost_assessment["narrative"],
                )
            except Exception as e:
                explanation = f"AI Error: {str(e)}"
        audit = generate_audit_trail(
            unit_id=0,
            cycle=0,
            prediction=inference.risk_score,
            shap_values=inference.top_features,
            counterfactual=counterfactual,
            decision=decision,
            cascade_nodes=propagation["active_nodes"],
        )
        return {
            "prediction": {
                "rul_prediction": inference.rul_prediction,
                "risk_score": inference.risk_score,
                "top_features": inference.top_features,
            },
            "digital_twin": digital_twin,
            "propagation": propagation,
            "decision": {
                "recommendation": decision.recommendation,
                "priority": decision.priority,
                "rationale": decision.rationale,
            },
            "cost_assessment": cost_assessment,
            "uncertainty": uncertainty,
            "counterfactual": counterfactual,
            "explanation": explanation,
            "audit": audit,
        }
