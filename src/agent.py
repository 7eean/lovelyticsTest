from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .data_utils import (
    answer_structured_question,
    build_customer_risk_profile,
    summarize_data,
    suspicious_transactions_markdown,
)
from .modeling import (
    predict_fraud_from_text,
    predict_purchase_from_text,
    score_existing_transactions,
)
from .rag import answer_knowledge_question, retrieve


@dataclass
class AgentResponse:
    intent: str
    answer: str
    tools_used: List[str] = field(default_factory=list)
    routing_reason: str = ""


def route_intent(question: str) -> Dict[str, str]:
    """Deterministic, auditable routing for the assessment prototype.

    A production version would likely use an LLM tool-calling router with guardrails,
    but explicit routing is easier to test and explain in a live interview.
    """
    q = question.lower()

    predictive_terms = [
        "predict",
        "expected purchase",
        "expected amount",
        "purchase amount",
        "probability",
        "is this transaction",
        "fraudulent:",
        "fraudulent transaction",
    ]
    knowledge_terms = [
        "what are",
        "explain",
        "summarize",
        "describe",
        "kyc",
        "pci",
        "aml",
        "gdpr",
        "common indicators",
        "machine learning approaches",
        "procedures",
        "compliance",
        "security",
        "regulatory",
        "chargeback",
        "identity verification",
    ]
    data_terms = [
        "how many",
        "average",
        "compare",
        "which customers",
        "which transactions",
        "highest risk",
        "top",
        "dataset",
        "patterns",
        "history",
        "failed attempts",
        "investigate",
        "suspicious",
        "international transactions",
        "domestic",
    ]

    has_prediction = any(term in q for term in predictive_terms)
    has_knowledge = any(term in q for term in knowledge_terms)
    has_data = any(term in q for term in data_terms)

    if has_prediction and (has_knowledge or "why" in q or "explain" in q):
        return {"intent": "hybrid_prediction", "reason": "Prediction request with explanatory or domain-knowledge context."}
    if ("suspicious" in q or "investigate" in q or "highest risk" in q) and ("why" in q or "explain" in q or "patterns" in q):
        return {"intent": "hybrid_investigation", "reason": "Investigation request requiring data ranking, model scoring, and explanation."}
    if has_prediction:
        return {"intent": "prediction", "reason": "Question asks for a model prediction or expected numeric output."}
    if has_data and has_knowledge:
        return {"intent": "hybrid_analysis", "reason": "Question combines structured data analysis with financial knowledge."}
    if has_data:
        return {"intent": "data_analysis", "reason": "Question can be answered from the structured CSV datasets."}
    if has_knowledge:
        return {"intent": "knowledge_retrieval", "reason": "Question asks for financial-domain concepts or compliance knowledge."}
    return {"intent": "hybrid_analysis", "reason": "No single narrow intent detected; using safe hybrid context."}


def _routing_block(intent: str, reason: str, tools: List[str]) -> str:
    tool_list = ", ".join(f"`{tool}`" for tool in tools)
    return (
        "#### Agent routing\n"
        f"- Intent: `{intent}`\n"
        f"- Reason: {reason}\n"
        f"- Tools used: {tool_list}\n\n"
    )


def _fraud_prediction_answer(question: str, include_knowledge: bool = False) -> AgentResponse:
    result = predict_fraud_from_text(question)
    label = "fraudulent" if result["prediction"] == 1 else "legitimate"
    sample = result["sample"].iloc[0].to_dict()

    fields = [
        "transaction_amount",
        "merchant_category",
        "is_international",
        "hour_of_day",
        "account_age_days",
        "failed_transactions_24h",
        "card_present",
        "cvv_match",
        "distance_from_home_km",
    ]
    interpreted = "\n".join([f"- `{k}`: {sample.get(k)}" for k in fields if k in sample])

    risk_level = "High" if result["fraud_probability"] >= 0.70 else "Medium" if result["fraud_probability"] >= 0.35 else "Low"
    answer = (
        "### Fraud prediction\n\n"
        f"The transaction is predicted as **{label}** with an estimated fraud probability of "
        f"**{result['fraud_probability']:.1%}**. Analyst risk band: **{risk_level}**.\n\n"
        "#### Interpreted transaction features\n"
        f"{interpreted}\n\n"
        "#### Model context\n"
        f"- Classifier: `{result['model_name']}`\n"
        f"- Holdout F1: **{result['metrics'].get('f1', 0):.3f}**\n"
        f"- Holdout ROC-AUC: **{result['metrics'].get('roc_auc', 0):.3f}**\n\n"
        "#### Analyst recommendation\n"
        "Use this as a triage signal, not an automated final decision. In production, the score should be combined "
        "with thresholds, policy rules, analyst feedback, and audit logging."
    )

    tools = ["fraud_model"]
    if include_knowledge:
        kb = answer_knowledge_question("fraud indicators international transaction failed attempts card not present account age", top_k=2)
        answer += "\n\n" + kb
        tools.append("knowledge_retriever")

    return AgentResponse("prediction", answer, tools, "Question asks for fraud inference.")


def _purchase_prediction_answer(question: str) -> AgentResponse:
    result = predict_purchase_from_text(question)
    sample = result["sample"].iloc[0].to_dict()
    fields = [
        "age",
        "membership_tier",
        "income_bracket",
        "num_transactions_last_month",
        "preferred_category",
        "avg_transaction_value",
        "loyalty_points",
    ]
    interpreted = "\n".join([f"- `{k}`: {sample.get(k)}" for k in fields if k in sample])
    answer = (
        "### Purchase amount prediction\n\n"
        f"Predicted purchase amount: **${result['predicted_purchase_amount']:,.2f}**.\n\n"
        "#### Interpreted customer inputs\n"
        f"{interpreted}\n\n"
        "#### Model context\n"
        f"- Regressor: `{result['model_name']}`\n"
        f"- Holdout RMSE: **${result['metrics'].get('rmse', 0):,.2f}**\n"
        f"- Holdout MAE: **${result['metrics'].get('mae', 0):,.2f}**\n\n"
        "This output is useful for scenario analysis and segmentation, not for making irreversible customer decisions."
    )
    return AgentResponse("prediction", answer, ["purchase_model"], "Question asks for purchase amount regression.")


def _hybrid_investigation_answer(question: str) -> AgentResponse:
    ranked = score_existing_transactions(limit=5)
    ranked_md = suspicious_transactions_markdown(limit=5, scored_frame=ranked)
    kb_chunks = retrieve("fraud indicators velocity international transaction failed attempts risk score", top_k=2)

    evidence = []
    for chunk in kb_chunks:
        snippet = chunk.text[:420].rsplit(" ", 1)[0]
        evidence.append(f"- `{chunk.source}` · relevance `{chunk.score:.2f}` — {snippet}...")

    answer = (
        "### Hybrid investigation result\n\n"
        "I ranked transactions using a composite investigation score, enriched the ranking with the trained fraud model "
        "probability, and grounded the explanation in the financial knowledge base.\n\n"
        f"{ranked_md}\n\n"
        "#### Knowledge evidence used for analyst reasoning\n"
        + "\n".join(evidence)
        + "\n\n#### Recommended investigation flow\n"
        "1. Review the top-ranked transactions first.\n"
        "2. Validate identity, device, location, failed attempts, and merchant context.\n"
        "3. Capture analyst outcome as feedback for model monitoring and future retraining.\n"
    )
    return AgentResponse(
        "hybrid_investigation",
        answer,
        ["pandas_analytics", "fraud_model", "knowledge_retriever"],
        "Suspicious transaction questions require data ranking, model scoring, and contextual explanation.",
    )


def _hybrid_analysis_answer(question: str) -> AgentResponse:
    structured = answer_structured_question(question)
    knowledge = answer_knowledge_question(question, top_k=3)
    summary = summarize_data()

    data_part = structured or (
        "Dataset summary:\n"
        f"- Fraud records: **{summary['fraud_rows']}**\n"
        f"- Purchase records: **{summary['purchase_rows']}**\n"
        f"- Fraud rate in sample: **{summary['fraud_rate']:.1%}**\n"
        f"- International transactions: **{summary['international_transactions']}**\n"
    )

    answer = (
        "### Hybrid analytical answer\n\n"
        "#### Structured data signal\n"
        f"{data_part}\n\n"
        "#### Financial knowledge context\n"
        f"{knowledge}\n\n"
        "#### Practical interpretation\n"
        "The production value of this design is that the analyst receives numbers, model signals, and policy/domain context "
        "in one workflow instead of switching between dashboards, notebooks, and static documentation."
    )
    return AgentResponse(
        "hybrid_analysis",
        answer,
        ["pandas_analytics", "knowledge_retriever"],
        "Question benefits from both structured data and financial-domain knowledge.",
    )


def answer(question: str) -> AgentResponse:
    route = route_intent(question)
    intent = route["intent"]
    reason = route["reason"]
    q = question.lower()

    if intent == "prediction" or intent == "hybrid_prediction":
        if "purchase amount" in q or "expected purchase" in q or "expected amount" in q:
            response = _purchase_prediction_answer(question)
        else:
            response = _fraud_prediction_answer(question, include_knowledge=(intent == "hybrid_prediction" or "why" in q or "explain" in q))
        response.intent = intent
        response.routing_reason = reason
        response.answer = _routing_block(response.intent, reason, response.tools_used) + response.answer
        return response

    if intent == "hybrid_investigation":
        response = _hybrid_investigation_answer(question)
        response.answer = _routing_block(response.intent, response.routing_reason, response.tools_used) + response.answer
        return response

    if intent == "data_analysis":
        structured = answer_structured_question(question)
        if structured:
            response = AgentResponse(intent, structured, ["pandas_analytics"], reason)
        else:
            response = _hybrid_analysis_answer(question)
            response.intent = "hybrid_analysis"
            response.routing_reason = "The exact structured query was not covered, so the agent returned a safe hybrid answer."
        response.answer = _routing_block(response.intent, response.routing_reason, response.tools_used) + response.answer
        return response

    if intent == "knowledge_retrieval":
        response = AgentResponse(intent, answer_knowledge_question(question), ["knowledge_retriever"], reason)
        response.answer = _routing_block(response.intent, response.routing_reason, response.tools_used) + response.answer
        return response

    response = _hybrid_analysis_answer(question)
    response.answer = _routing_block(response.intent, response.routing_reason, response.tools_used) + response.answer
    return response
