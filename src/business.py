from __future__ import annotations

from typing import Any

from src.config import (
    DEFAULT_DELAY_DISRUPTION_COST,
    DEFAULT_EMERGENCY_GROUNDING_COST,
    DEFAULT_IMMEDIATE_MAINTENANCE_COST,
    DEFAULT_MONITORING_FLIGHT_COST,
    DEFAULT_RISK_BUFFER_COST,
)


def calculate_maintenance_costs(
    risk_score: float,
    anomaly_score: float,
    anomaly_probability: float,
    rul_prediction: float,
) -> dict[str, Any]:
    severity = max(risk_score, anomaly_probability)
    urgency_multiplier = 1.0 + max(0.0, (40.0 - min(rul_prediction, 40.0)) / 80.0)
    immediate_cost = DEFAULT_IMMEDIATE_MAINTENANCE_COST * urgency_multiplier

    disruption_probability = min(0.99, 0.55 * risk_score + 0.45 * anomaly_probability)
    degraded_operation_cost = DEFAULT_MONITORING_FLIGHT_COST * (1.0 + anomaly_score * 8.0)
    delay_cost = DEFAULT_DELAY_DISRUPTION_COST * (0.4 + severity)
    grounding_cost = DEFAULT_EMERGENCY_GROUNDING_COST * disruption_probability
    buffer_cost = DEFAULT_RISK_BUFFER_COST * max(0.0, 1.0 - min(rul_prediction / 100.0, 1.0))

    defer_cost = degraded_operation_cost + delay_cost + grounding_cost + buffer_cost
    savings_if_maintained_now = defer_cost - immediate_cost

    if savings_if_maintained_now > 50000:
        recommendation = "Maintain immediately"
    elif savings_if_maintained_now > 15000:
        recommendation = "Schedule maintenance in the next turnaround"
    else:
        recommendation = "Monitor closely and defer short-term"

    narrative = (
        f"Immediate maintenance is estimated at ₹{immediate_cost:,.0f}. "
        f"Deferring is estimated at ₹{defer_cost:,.0f} once delay, grounding, and disruption exposure are included."
    )

    return {
        "immediate_maintenance_cost": round(immediate_cost, 2),
        "defer_cost": round(defer_cost, 2),
        "savings_if_maintained_now": round(savings_if_maintained_now, 2),
        "disruption_probability": round(disruption_probability, 4),
        "recommendation": recommendation,
        "narrative": narrative,
    }
