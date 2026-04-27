from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_metadata, load_prepared_dataset
from src.causal_engine import build_bayesian_network, query_failure_probability
from src.data_loader import load_default_cmapss_dataset
from src.config import AUDIT_DIR, DEFAULT_METADATA_PATH, PLOTS_DIR
from src.pipeline import AeroXAIPipeline
from src.propagation import build_propagation_graph, save_propagation_plot
from src.xai_engine import (
    extract_attention_weights,
    lime_explain_sample,
    save_attention_heatmap,
    save_shap_summary_plot,
    shap_explain_sequence_model,
)


def main() -> None:
    prepared = load_prepared_dataset()
    metadata = load_metadata(DEFAULT_METADATA_PATH)
    pipeline = AeroXAIPipeline()

    if pipeline.model is None:
        raise RuntimeError("No trained model artifact found. Run scripts/train_fd002.py first.")

    risk_predictions = pipeline.model.predict(prepared.X_test, verbose=0)[1].reshape(-1)
    sample_index = int(np.argmax(risk_predictions))
    sample = prepared.X_test[sample_index]
    sample_meta = prepared.metadata["test_index"][sample_index]

    shap_result = shap_explain_sequence_model(
        pipeline.model,
        prepared.X_train,
        prepared.X_test[:32],
        prepared.feature_columns,
    )
    shap_plot = save_shap_summary_plot(
        shap_result["raw_values"],
        prepared.X_test[:32],
        prepared.feature_columns,
        PLOTS_DIR / "fd002_shap_summary.png",
    )

    lime_result = lime_explain_sample(
        pipeline.model,
        prepared.X_train[:128],
        sample,
        prepared.feature_columns,
    )

    attention_weights = extract_attention_weights(pipeline.model, prepared.X_test[:3])
    attention_plot = save_attention_heatmap(attention_weights, PLOTS_DIR / "fd002_attention_heatmap.png")

    package = pipeline.decision_package(sample, "engineer")
    graph_payload = package["propagation"]["graph"]
    propagation_graph = build_propagation_graph({node["id"]: node["risk_score"] for node in graph_payload["nodes"]})
    propagation_plot = save_propagation_plot(propagation_graph, PLOTS_DIR / "fd002_propagation_graph.png")

    bundle = load_default_cmapss_dataset("FD002")
    bayesian_model = build_bayesian_network(bundle.train.sample(n=12000, random_state=7))
    causal_query = query_failure_probability(
        bayesian_model,
        {"ThermalStress": "high", "HydraulicPressure": "low"},
    )

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = AUDIT_DIR / "fd002_sample_audit.json"
    package["audit"]["unit_id"] = sample_meta["unit"]
    package["audit"]["cycle"] = sample_meta["cycle"]
    package["audit"]["lime"] = lime_result["as_list"]
    package["audit"]["metadata_subset"] = metadata.get("subset", "FD002")
    package["audit"]["causal_query"] = causal_query
    audit_path.write_text(json.dumps(package["audit"], indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "sample_unit": sample_meta["unit"],
                "sample_cycle": sample_meta["cycle"],
                "risk_score": package["prediction"]["risk_score"],
                "causal_query": causal_query,
                "shap_plot": str(Path(shap_plot)),
                "attention_plot": str(Path(attention_plot)),
                "propagation_plot": str(Path(propagation_plot)),
                "audit_path": str(audit_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
