from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.config import BASELINE_CYCLES, PLOTS_DIR, PROPAGATION_EDGES, SUBSYSTEM_SENSOR_MAP


def compute_subsystem_anomaly_scores(
    df: pd.DataFrame,
    unit_id: int,
    cycle: int | None = None,
) -> dict[str, float]:
    unit_df = df[df["unit"] == unit_id].sort_values("cycle")
    if unit_df.empty:
        raise ValueError(f"Unit {unit_id} is not present in the dataset.")

    cycle = cycle or int(unit_df["cycle"].max())
    current_row = unit_df[unit_df["cycle"] == cycle]
    if current_row.empty:
        raise ValueError(f"Cycle {cycle} is not available for unit {unit_id}.")

    baseline = unit_df[unit_df["cycle"] <= BASELINE_CYCLES]
    baseline_means = baseline.mean(numeric_only=True)
    baseline_stds = baseline.std(numeric_only=True).replace(0, 1e-6)

    scores: dict[str, float] = {}
    for subsystem, sensors in SUBSYSTEM_SENSOR_MAP.items():
        active_sensors = [sensor for sensor in sensors if sensor in unit_df.columns]
        deviations = np.abs(current_row.iloc[0][active_sensors] - baseline_means[active_sensors]) / baseline_stds[active_sensors]
        scores[subsystem] = float(np.clip(deviations.mean() / 3.0, 0.0, 1.0))
    return scores


def build_propagation_graph(anomaly_scores: dict[str, float]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for node, risk_score in anomaly_scores.items():
        graph.add_node(node, risk_score=float(risk_score))

    for source, target in PROPAGATION_EDGES:
        source_score = anomaly_scores.get(source, 0.0)
        if source == "Thermal" and target == "Hydraulic":
            probability = 0.72 if source_score > 0.6 else 0.35
        else:
            probability = float(np.clip(0.25 + (source_score * 0.6), 0.0, 0.95))
        graph.add_edge(source, target, probability=probability)

    return graph


def active_propagation_nodes(graph: nx.DiGraph, threshold: float = 0.6) -> list[str]:
    return [
        str(node)
        for node, attributes in graph.nodes(data=True)
        if float(attributes.get("risk_score", 0.0)) >= threshold
    ]


def graph_to_payload(graph: nx.DiGraph) -> dict[str, Any]:
    return {
        "nodes": [
            {"id": str(node), "risk_score": float(attributes.get("risk_score", 0.0))}
            for node, attributes in graph.nodes(data=True)
        ],
        "edges": [
            {
                "source": str(source),
                "target": str(target),
                "probability": float(attributes.get("probability", 0.0)),
            }
            for source, target, attributes in graph.edges(data=True)
        ],
    }


def save_propagation_plot(graph: nx.DiGraph, destination: str | Path | None = None) -> str:
    import matplotlib.pyplot as plt

    destination = Path(destination or PLOTS_DIR / "propagation_graph.png")
    plt.figure(figsize=(10, 6))
    positions = nx.spring_layout(graph, seed=7)
    node_colors = [graph.nodes[node].get("risk_score", 0.0) for node in graph.nodes]
    edge_labels = {(u, v): f"{data['probability']:.2f}" for u, v, data in graph.edges(data=True)}
    nx.draw_networkx(
        graph,
        pos=positions,
        with_labels=True,
        node_color=node_colors,
        node_size=2400,
        cmap=plt.cm.OrRd,
        arrows=True,
    )
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=edge_labels, font_size=8)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(destination, dpi=200)
    plt.close()
    return str(destination)
