from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import openai
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.engine_copilot import build_engine_chat_context
from src.live_demo import fleet_sequences, list_available_replays, unit_sequences
from src.explanation_generator import chat_with_engine
from src.pipeline import AeroXAIPipeline

app = FastAPI(title="AeroXAI API", version="1.0.0")
pipeline = AeroXAIPipeline()
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


class SequenceRequest(BaseModel):
    sequence: list[list[float]] = Field(..., description="A 2D sensor window with shape (timesteps, features).")
    role: str = Field(default="engineer")


class WhatIfRequest(SequenceRequest):
    adjustments: dict[str, float] = Field(default_factory=dict, description="Feature multiplier deltas by feature name. Example: {'s4': 0.1}.")


class ChatRequest(SequenceRequest):
    question: str = Field(..., description="Natural-language question about the current engine.")
    unit_id: int | None = Field(default=None)
    cycle: int | None = Field(default=None)
    subset: str = Field(default="FD002")
    split: str = Field(default="test")


def apply_scenario(sequence: np.ndarray, scenario: str | None) -> np.ndarray:
    scenario = (scenario or "normal").lower()
    adjusted = np.asarray(sequence, dtype=np.float32).copy()
    feature_count = adjusted.shape[1]

    def scale(indexes: list[int], factor: float) -> None:
        for index in indexes:
            if 0 <= index < feature_count:
                adjusted[:, index] *= factor

    if scenario == "overheat":
        scale([2, 4, 10], 1.18)
    elif scenario == "pressure_drop":
        scale([3, 5, 6], 0.82)
    elif scenario == "vibration_spike":
        scale([11, 12, 13], 1.22)
    return adjusted


def apply_feature_adjustments(sequence: np.ndarray, feature_names: list[str], adjustments: dict[str, float]) -> np.ndarray:
    adjusted = np.asarray(sequence, dtype=np.float32).copy()
    feature_index = {name: idx for idx, name in enumerate(feature_names)}
    for feature_name, delta in adjustments.items():
        idx = feature_index.get(feature_name)
        if idx is None:
            continue
        adjusted[:, idx] = adjusted[:, idx] * (1.0 + float(delta))
    return adjusted


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/frontend/")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": pipeline.model is not None,
        "rul_model_loaded": pipeline.rul_model is not None,
        "digital_twin_loaded": pipeline.digital_twin is not None,
        "preferred_rul_source": "dedicated"
        if pipeline.rul_model is not None and pipeline._dedicated_rul_rmse() < pipeline._dual_model_rul_rmse()
        else "dual_head_or_heuristic",
        "feature_count": len(pipeline.feature_names),
    }


@app.get("/live/options")
def live_options() -> dict[str, Any]:
    return list_available_replays()


@app.get("/live/fleet")
def live_fleet(
    subset: str = Query(default="FD002"),
    split: str = Query(default="test"),
    limit: int = Query(default=12, ge=1, le=50),
    scenario: str = Query(default="normal"),
) -> dict[str, Any]:
    replay = fleet_sequences(subset=subset, split=split)
    rows: list[dict[str, Any]] = []
    for sequence, meta, true_rul in zip(replay["X"], replay["metadata"], replay["y_rul"]):
        package = pipeline.decision_package(apply_scenario(sequence, scenario), "engineer", skip_llm=True)
        rows.append(
            {
                "unit_id": int(meta["unit"]),
                "cycle": int(meta["cycle"]),
                "risk_score": float(package["prediction"]["risk_score"]),
                "rul_prediction": float(package["prediction"]["rul_prediction"]),
                "true_rul": float(true_rul),
                "priority": package["decision"]["priority"],
                "anomaly_probability": float(package["digital_twin"]["anomaly_probability"]),
                "defer_cost": float(package["cost_assessment"]["defer_cost"]),
            }
        )
    rows.sort(key=lambda item: item["risk_score"], reverse=True)
    return {
        "subset": replay["subset"],
        "split": replay["split"],
        "scenario": scenario,
        "rows": rows[:limit],
    }


@app.post("/predict")
def predict(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role)
    return package["prediction"]


@app.post("/decision")
def decision(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role, skip_llm=True)
    package["sequence"] = request.sequence
    # After base analysis, try to generate LLM explanation separately (non-fatal)
    try:
        from src.explanation_generator import generate_explanation
        package["explanation"] = generate_explanation(
            risk_score=package["prediction"]["risk_score"],
            top_features=package["prediction"]["top_features"],
            role=request.role,
            counterfactual=package["counterfactual"].get("message", ""),
            digital_twin_status=package["digital_twin"]["status"],
            cost_summary=package["cost_assessment"]["narrative"],
        )
    except Exception:
        pass  # Keep the skip_llm placeholder if rate limited
    return package


@app.post("/explain")
def explain(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role)
    return {
        "explanation": package["explanation"],
        "top_features": package["prediction"]["top_features"],
        "risk_score": package["prediction"]["risk_score"],
    }


@app.post("/counterfactual")
def counterfactual(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role)
    return package["counterfactual"]


@app.post("/propagation")
def propagation(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role)
    return package["propagation"]


@app.post("/audit")
def audit(request: SequenceRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role)
    return package["audit"]


@app.post("/whatif")
def whatif(request: WhatIfRequest) -> dict[str, Any]:
    base_sequence = np.asarray(request.sequence, dtype=np.float32)
    feature_names = pipeline.feature_names_for_sequence(base_sequence)
    adjusted_sequence = apply_feature_adjustments(base_sequence, feature_names, request.adjustments)

    base_package = pipeline.decision_package(base_sequence, request.role, skip_llm=True)
    adjusted_package = pipeline.decision_package(adjusted_sequence, request.role, skip_llm=True)
    return {
        "base": base_package,
        "adjusted": adjusted_package,
        "adjustments": request.adjustments,
        "delta": {
            "risk_score": float(adjusted_package["prediction"]["risk_score"] - base_package["prediction"]["risk_score"]),
            "rul_prediction": float(adjusted_package["prediction"]["rul_prediction"] - base_package["prediction"]["rul_prediction"]),
        },
        "feature_names": feature_names,
        "sequence": adjusted_sequence.tolist(),
    }


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    package = pipeline.decision_package(np.asarray(request.sequence, dtype=np.float32), request.role, skip_llm=True)
    engine_context = build_engine_chat_context(
        sequence=np.asarray(request.sequence, dtype=np.float32),
        feature_names=pipeline.feature_names_for_sequence(np.asarray(request.sequence, dtype=np.float32)),
        decision_package=package,
        subset=request.subset,
        split=request.split,
        unit_id=request.unit_id,
        cycle=request.cycle,
    )
    try:
        answer = chat_with_engine(engine_context, request.question)
    except openai.RateLimitError:
        answer = (
            "⚠️ Daily AI limit reached (50 free requests/day). "
            "The Co-Pilot resets tomorrow at 5:30 AM IST. "
            "All charts, replay, and cost analysis are still fully working!"
        )
    except BaseException as exc:
        answer = f"Co-Pilot error: {exc}"
    return {
        "answer": answer,
        "engine_context": engine_context,
    }


@app.websocket("/ws/live/replay")
async def live_replay(
    websocket: WebSocket,
    subset: str = Query(default="FD002"),
    split: str = Query(default="test"),
    unit_id: int | None = Query(default=None),
    role: str = Query(default="engineer"),
    interval_ms: int = Query(default=800),
    scenario: str = Query(default="normal"),
    start_index: int = Query(default=0),
) -> None:
    await websocket.accept()
    try:
        replay = unit_sequences(subset=subset, split=split, unit_id=unit_id)
        start_index = max(0, min(start_index, len(replay["metadata"]) - 1))
        await websocket.send_json(
            {
                "type": "meta",
                "subset": replay["subset"],
                "split": replay["split"],
                "unit_id": replay["unit_id"],
                "window_count": len(replay["metadata"]),
                "scenario": scenario,
                "start_index": start_index,
            }
        )
        for step_index, (sequence, meta, true_rul, true_failure) in enumerate(
            zip(replay["X"][start_index:], replay["metadata"][start_index:], replay["y_rul"][start_index:], replay["y_failure"][start_index:]),
            start=start_index,
        ):
            live_sequence = apply_scenario(sequence, scenario)
            package = pipeline.decision_package(np.asarray(live_sequence, dtype=np.float32), role, skip_llm=True)
            package["sequence"] = live_sequence.tolist()
            package["stream"] = {
                "subset": replay["subset"],
                "split": replay["split"],
                "unit_id": replay["unit_id"],
                "cycle": meta["cycle"],
                "step_index": step_index,
                "scenario": scenario,
                "true_rul": float(true_rul),
                "true_failure": int(true_failure),
            }
            await websocket.send_json(package)
            await asyncio.sleep(max(interval_ms, 50) / 1000)
        await websocket.send_json({"type": "complete", "unit_id": replay["unit_id"]})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close()
