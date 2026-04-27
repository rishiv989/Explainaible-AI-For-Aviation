from __future__ import annotations

from typing import Any

import numpy as np

from src.live_demo import fleet_sequences, unit_sequences


def _as_float_list(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float32).tolist()]


def _trend_label(delta: float, magnitude: float) -> str:
    if magnitude < 0.15:
        return "stable"
    if delta > 0:
        return "rising"
    return "falling"


def summarize_sequence_trends(
    sequence: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2 or len(sequence) < 2:
        return []

    early_window = sequence[: min(5, len(sequence))]
    recent_window = sequence[-min(5, len(sequence)) :]
    baseline = np.mean(early_window, axis=0)
    recent = np.mean(recent_window, axis=0)
    delta = recent - baseline
    variability = np.std(sequence, axis=0) + 1e-6
    normalized_shift = delta / variability

    ranked_indices = np.argsort(np.abs(normalized_shift))[::-1][:top_k]
    items: list[dict[str, Any]] = []
    for idx in ranked_indices:
        items.append(
            {
                "feature": feature_names[idx],
                "baseline": float(baseline[idx]),
                "recent": float(recent[idx]),
                "delta": float(delta[idx]),
                "normalized_shift": float(normalized_shift[idx]),
                "trend": _trend_label(float(delta[idx]), float(abs(normalized_shift[idx]))),
            }
        )
    return items


def retrieve_similar_cases(
    sequence: np.ndarray,
    subset: str = "FD002",
    split: str = "test",
    exclude_unit_id: int | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    fleet = fleet_sequences(subset=subset, split=split)
    current_last = np.asarray(sequence, dtype=np.float32)[-1]
    fleet_last = np.asarray(fleet["X"], dtype=np.float32)[:, -1, :]
    scale = np.std(fleet_last, axis=0) + 1e-6
    distances = np.linalg.norm((fleet_last - current_last) / scale, axis=1)

    candidates: list[dict[str, Any]] = []
    for idx, (meta, true_rul, true_failure, distance) in enumerate(
        zip(fleet["metadata"], fleet["y_rul"], fleet["y_failure"], distances)
    ):
        unit_id = int(meta["unit"])
        if exclude_unit_id is not None and unit_id == int(exclude_unit_id):
            continue
        candidates.append(
            {
                "index": idx,
                "unit_id": unit_id,
                "cycle": int(meta["cycle"]),
                "true_rul": float(true_rul),
                "true_failure": int(true_failure),
                "distance": float(distance),
            }
        )

    candidates.sort(key=lambda item: item["distance"])
    return candidates[:top_k]


def retrieve_unit_history(
    subset: str,
    split: str,
    unit_id: int | None,
    cycle: int | None,
) -> dict[str, Any]:
    if unit_id is None:
        return {"available": False}

    replay = unit_sequences(subset=subset, split=split, unit_id=unit_id)
    metadata = replay["metadata"]
    cycles = [int(item["cycle"]) for item in metadata]

    if not cycles:
        return {"available": False}

    if cycle is None:
        anchor_index = len(cycles) - 1
    else:
        anchor_index = min(range(len(cycles)), key=lambda idx: abs(cycles[idx] - int(cycle)))

    start_index = max(0, anchor_index - 4)
    recent_cycles = cycles[start_index : anchor_index + 1]
    recent_rul = np.asarray(replay["y_rul"][start_index : anchor_index + 1], dtype=np.float32)
    recent_failure = np.asarray(replay["y_failure"][start_index : anchor_index + 1], dtype=np.float32)

    rul_drift = float(recent_rul[-1] - recent_rul[0]) if len(recent_rul) > 1 else 0.0
    return {
        "available": True,
        "unit_id": int(unit_id),
        "matched_cycle": int(cycles[anchor_index]),
        "recent_cycles": recent_cycles,
        "recent_true_rul": _as_float_list(recent_rul),
        "recent_failure_labels": _as_float_list(recent_failure),
        "rul_drift": rul_drift,
    }


def build_engine_chat_context(
    sequence: np.ndarray,
    feature_names: list[str],
    decision_package: dict[str, Any],
    subset: str = "FD002",
    split: str = "test",
    unit_id: int | None = None,
    cycle: int | None = None,
) -> dict[str, Any]:
    trends = summarize_sequence_trends(sequence, feature_names, top_k=5)
    history = retrieve_unit_history(subset=subset, split=split, unit_id=unit_id, cycle=cycle)
    similar_cases = retrieve_similar_cases(
        sequence,
        subset=subset,
        split=split,
        exclude_unit_id=unit_id,
        top_k=3,
    )

    return {
        "subset": subset,
        "split": split,
        "unit_id": unit_id,
        "cycle": cycle,
        "risk_score": float(decision_package["prediction"]["risk_score"]),
        "rul_prediction": float(decision_package["prediction"]["rul_prediction"]),
        "top_features": decision_package["prediction"]["top_features"][:5],
        "digital_twin": decision_package["digital_twin"],
        "decision": decision_package["decision"],
        "cost_assessment": decision_package["cost_assessment"],
        "trend_summary": trends,
        "unit_history": history,
        "similar_cases": similar_cases,
    }
