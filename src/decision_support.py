from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass
class DecisionOutcome:
    recommendation: str
    priority: str
    rationale: str


def recommend_action(risk_score: float, active_node_count: int) -> DecisionOutcome:
    if risk_score < 0.40 and active_node_count <= 1:
        return DecisionOutcome(
            recommendation="Continue normal operation",
            priority="Low",
            rationale="Risk remains below the alert threshold and cascade spread is limited.",
        )
    if risk_score < 0.60 and active_node_count <= 2:
        return DecisionOutcome(
            recommendation="Schedule maintenance within 5 cycles",
            priority="Medium",
            rationale="Moderate risk is present with early subsystem propagation.",
        )
    if risk_score < 0.80 and active_node_count <= 3:
        return DecisionOutcome(
            recommendation="Priority inspection before next flight",
            priority="High",
            rationale="Risk and propagation indicate deterioration that should be checked before dispatch.",
        )
    return DecisionOutcome(
        recommendation="Ground aircraft immediately",
        priority="Critical",
        rationale="Severe risk and cascade spread indicate a safety-critical condition.",
    )


def compute_confidence(risk_score: float) -> float:
    return float(min(0.99, 0.5 + abs(risk_score - 0.5)))


def generate_audit_trail(
    unit_id: int,
    cycle: int,
    prediction: float,
    shap_values: list[dict[str, float]] | dict[str, Any],
    counterfactual: dict[str, Any],
    decision: DecisionOutcome,
    cascade_nodes: list[str],
) -> dict[str, Any]:
    evidence_blob = f"{unit_id}|{cycle}|{prediction}|{shap_values}|{counterfactual}|{cascade_nodes}"
    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "unit_id": unit_id,
        "cycle": cycle,
        "risk_score": float(prediction),
        "model_confidence": compute_confidence(prediction),
        "top_features": shap_values,
        "counterfactual_action": counterfactual,
        "cascade_nodes": cascade_nodes,
        "recommended_action": decision.recommendation,
        "priority": decision.priority,
        "rationale": decision.rationale,
        "evidence_hash": hashlib.sha256(evidence_blob.encode("utf-8")).hexdigest(),
    }
