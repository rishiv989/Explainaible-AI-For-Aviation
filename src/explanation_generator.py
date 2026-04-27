from __future__ import annotations

import os

from src.config import ROLE_PROMPTS


def _llm_client_config(model_name: str | None = None) -> dict[str, object] | None:
    # Priority 1: Groq (fastest, 6000 req/day free)
    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        return {
            "provider": "groq",
            "api_key": groq_api_key,
            "model_name": model_name or os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile"),
        }

    # Priority 2: OpenRouter fallback
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_api_key:
        return {
            "provider": "openrouter",
            "api_key": openrouter_api_key,
            "base_url": os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            "model_name": model_name or os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free"),
            "default_headers": {
                "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:8000"),
                "X-Title": os.getenv("OPENROUTER_APP_NAME", "AeroXAI"),
            },
        }

    # Priority 3: OpenAI fallback
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        config: dict[str, object] = {
            "provider": "openai",
            "api_key": openai_api_key,
            "model_name": model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        }
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            config["base_url"] = base_url
        return config

    return None


def _call_llm(llm_config: dict, prompt: str) -> str:
    """Unified LLM caller that supports Groq, OpenRouter, and OpenAI."""
    provider = llm_config.get("provider", "openai")

    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=str(llm_config["api_key"]))
        response = client.chat.completions.create(
            model=str(llm_config["model_name"]),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.4,
        )
        return response.choices[0].message.content or ""

    # OpenRouter / OpenAI path
    from openai import OpenAI
    client_kwargs: dict = {"api_key": str(llm_config["api_key"])}
    if llm_config.get("base_url"):
        client_kwargs["base_url"] = str(llm_config["base_url"])
    if llm_config.get("default_headers"):
        client_kwargs["default_headers"] = llm_config["default_headers"]
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=str(llm_config["model_name"]),
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.4,
    )
    return response.choices[0].message.content or ""


def _fallback_explanation(
    risk_score: float,
    top_features: list[dict[str, float]],
    role: str,
    counterfactual: str,
    digital_twin_status: str,
    cost_summary: str,
) -> str:
    feature_summary = ", ".join(item["feature"] for item in top_features[:3]) or "sensor anomalies"
    if role == "pilot":
        return (
            f"Aircraft failure risk is {risk_score:.2f}. The strongest drivers are {feature_summary}. "
            f"Recommended action: focus on immediate safety checks before dispatch. "
            f"Digital twin status: {digital_twin_status}. Counterfactual insight: {counterfactual}"
        )
    if role == "engineer":
        return (
            f"Current failure risk is {risk_score:.2f}. The dominant contributing indicators are {feature_summary}. "
            f"Inspect the associated subsystem chain, validate trend shifts in the affected sensors, "
            f"and confirm whether the suggested counterfactual adjustment is physically plausible. "
            f"Digital twin status: {digital_twin_status}. Counterfactual result: {counterfactual}. {cost_summary}"
        )
    return (
        f"Risk score {risk_score:.2f} indicates a material safety concern driven by {feature_summary}. "
        f"The evidence package links model output, dominant feature contributions, and a counterfactual mitigation path. "
        f"Digital twin result: {digital_twin_status}. Counterfactual finding: {counterfactual}. {cost_summary}"
    )


def build_prompt(
    risk_score: float,
    top_features: list[dict[str, float]],
    role: str,
    counterfactual: str,
    digital_twin_status: str,
    cost_summary: str,
) -> str:
    role = role.lower()
    role_instruction = ROLE_PROMPTS.get(role, ROLE_PROMPTS["engineer"])
    return f"""
You are an aviation AI assistant generating a safety explanation for a {role}.

Failure risk score: {risk_score:.2f}
Top contributing factors: {top_features}
Counterfactual insight: {counterfactual}
Digital twin status: {digital_twin_status}
Maintenance economics: {cost_summary}

{role_instruction}
Keep the tone precise, safety-oriented, and evidence based.
""".strip()


def generate_explanation(
    risk_score: float,
    top_features: list[dict[str, float]],
    role: str,
    counterfactual: str,
    digital_twin_status: str,
    cost_summary: str,
    model_name: str | None = None,
) -> str:
    prompt = build_prompt(risk_score, top_features, role, counterfactual, digital_twin_status, cost_summary)
    llm_config = _llm_client_config(model_name)
    if llm_config is None:
        return _fallback_explanation(risk_score, top_features, role.lower(), counterfactual, digital_twin_status, cost_summary)
    try:
        return _call_llm(llm_config, prompt)
    except Exception:
        return _fallback_explanation(risk_score, top_features, role.lower(), counterfactual, digital_twin_status, cost_summary)


def _fallback_engine_chat(
    engine_context: dict[str, object],
    question: str,
) -> str:
    top_features = engine_context.get("top_features", [])
    feature_summary = ", ".join(item["feature"] for item in top_features[:3]) if isinstance(top_features, list) else "sensor anomalies"
    risk_score = float(engine_context.get("risk_score", 0.0))
    rul_prediction = float(engine_context.get("rul_prediction", 0.0))
    digital_twin = engine_context.get("digital_twin", {})
    decision = engine_context.get("decision", {})
    cost_assessment = engine_context.get("cost_assessment", {})
    trend_summary = engine_context.get("trend_summary", [])
    similar_cases = engine_context.get("similar_cases", [])
    unit_history = engine_context.get("unit_history", {})

    twin_status = str(digital_twin.get("status", "Digital twin unavailable")) if isinstance(digital_twin, dict) else "Digital twin unavailable"
    recommendation = str(decision.get("recommendation", "Inspect the highest-impact subsystem.")) if isinstance(decision, dict) else "Inspect the highest-impact subsystem."
    cost_summary = str(cost_assessment.get("narrative", "")) if isinstance(cost_assessment, dict) else ""
    trend_text = ""
    if isinstance(trend_summary, list) and trend_summary:
        trend_text = "; ".join(
            f"{item['feature']} is {item['trend']} ({item['delta']:+.2f})"
            for item in trend_summary[:3]
            if isinstance(item, dict)
        )
    neighbor_text = ""
    if isinstance(similar_cases, list) and similar_cases:
        neighbor = similar_cases[0]
        if isinstance(neighbor, dict):
            neighbor_text = (
                f"Nearest similar fleet case is unit {neighbor.get('unit_id')} at cycle {neighbor.get('cycle')} "
                f"with true RUL {float(neighbor.get('true_rul', 0.0)):.0f}."
            )
    history_text = ""
    if isinstance(unit_history, dict) and unit_history.get("available"):
        history_text = (
            f"Recent unit history spans cycles {unit_history.get('recent_cycles', [])} "
            f"with true RUL drift {float(unit_history.get('rul_drift', 0.0)):.0f}."
        )
    return (
        f"You asked: {question}\n"
        f"Engine risk is {risk_score:.2f} with about {rul_prediction:.0f} cycles of predicted life left. "
        f"The strongest signals are {feature_summary}. Digital twin status: {twin_status}. "
        f"Trend summary: {trend_text or 'recent movement is limited'}. "
        f"{neighbor_text} {history_text} Recommended action: {recommendation}. {cost_summary}"
    )


def chat_with_engine(
    engine_context: dict[str, object],
    question: str,
    model_name: str | None = None,
) -> str:
    llm_config = _llm_client_config(model_name)
    if llm_config is None:
        return _fallback_engine_chat(engine_context, question)
    try:
        return _call_llm(llm_config, prompt)
    except Exception:
        return _fallback_engine_chat(engine_context, question)
