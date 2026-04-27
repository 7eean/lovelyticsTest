from __future__ import annotations

import json

import streamlit as st

from src.agent import answer
from src.config import METRICS_PATH
from src.data_utils import get_high_risk_transactions, load_fraud_data, load_purchase_data, summarize_data
from src.modeling import load_or_train_models, score_existing_transactions, train_all
from src.rag import build_rag_index
from src.reporting import write_data_insights


st.set_page_config(
    page_title="Financial AI Agent | Lovelytics GenAI Assessment",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-title {font-size: 2.2rem; font-weight: 850; margin-bottom: .15rem;}
        .subtitle {font-size: 1rem; color: #64748b; margin-bottom: 1.25rem;}
        .badge {display:inline-block; padding:.2rem .55rem; border-radius:999px; background:#f1f5f9; border:1px solid #e2e8f0; margin-right:.35rem; font-size:.8rem;}
        div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0; padding: 1rem; border-radius: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🛡️ Financial AI Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Senior AI Engineer prototype: structured analytics + ML inference + cited local RAG for financial fraud analysts.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<span class="badge">Local-first</span><span class="badge">No paid API required</span><span class="badge">ML + RAG + Analytics</span><span class="badge">Interview demo-ready</span>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Demo controls")
    if st.button("Train / refresh models + RAG", type="primary"):
        with st.spinner("Training models, rebuilding local RAG index, and writing reports..."):
            metrics = train_all()
            build_rag_index()
            write_data_insights(metrics)
        st.success("Artifacts refreshed.")
        st.json(metrics)

    st.divider()
    st.subheader("Recommended demo questions")
    examples = [
        "Which transactions look suspicious and why? Show me the top 5 with explanations",
        "How many international transactions are in the dataset?",
        "What's the average transaction amount for fraudulent vs legitimate transactions?",
        "How many transactions had more than 3 failed attempts in 24 hours?",
        "Compare purchase patterns between Gold and Silver membership tiers",
        "What fraud patterns exist in international transactions vs domestic ones?",
        "Analyze customer CUST7823's transaction history and assess their fraud risk",
        "Predict if this transaction is fraudulent: $1,250 purchase at electronics store, international, 3am, from a 2-month-old account",
        "What's the expected purchase amount for a 45-year-old customer with Platinum membership who made 20 transactions last month in the Home category?",
        "What are the common indicators of credit card fraud?",
        "Explain the KYC procedures for high-risk customers",
        "What are the key components of PCI DSS compliance?",
        "Summarize the machine learning approaches for fraud detection",
    ]
    selected = st.selectbox("Load an example", [""] + examples)

# Warm-up. This trains only when artifacts are missing.
load_or_train_models()
summary = summarize_data()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Fraud records", summary["fraud_rows"])
c2.metric("Purchase records", summary["purchase_rows"])
c3.metric("Fraud rate", f"{summary['fraud_rate']:.1%}")
c4.metric("International tx", summary["international_transactions"])
c5.metric("Avg purchase", f"${summary['avg_purchase_amount']:,.0f}")

st.divider()

left, right = st.columns([2, 1])
with left:
    question = st.text_area(
        "Ask the agent",
        value=selected or "Which transactions look suspicious and why? Show me the top 5 with explanations",
        height=125,
        help="The agent routes the question to data analysis, ML prediction, knowledge retrieval, or hybrid mode.",
    )
    run = st.button("Run agent", type="primary")

with right:
    st.markdown("#### Agent capabilities")
    st.markdown(
        "- Intent routing with visible tool trace\n"
        "- Pandas analytics over CSV datasets\n"
        "- Fraud classification model with probability output\n"
        "- Purchase amount regression model\n"
        "- Local RAG over 20 markdown documents\n"
        "- Cited source snippets from the knowledge base\n"
        "- Production roadmap with Databricks / MLflow path"
    )

if run:
    with st.spinner("Routing request and executing analytical tools..."):
        result = answer(question)
    st.subheader(f"Agent response · intent: `{result.intent}`")
    st.markdown(result.answer)

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Investigation queue",
    "Model metrics",
    "Assessment checklist",
    "Fraud dataset",
    "Purchase dataset",
])

with tab1:
    st.markdown(
        "Transactions ranked by a blended priority score: transparent investigation score + fraud model probability. "
        "This is the workflow a fraud analyst would use to decide what to review first."
    )
    st.dataframe(score_existing_transactions(10), use_container_width=True)

with tab2:
    if METRICS_PATH.exists():
        st.json(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
    else:
        st.info("Metrics will be generated after running `python train_models.py` or pressing the refresh button.")

with tab3:
    st.markdown(
        """
        ### PDF requirement coverage

        | Requirement | Implemented |
        |---|---|
        | Fraud detection model | ✅ `RandomForestClassifier` pipeline |
        | Purchase prediction model | ✅ `GradientBoostingRegressor` pipeline |
        | Natural language interface | ✅ Streamlit agent workspace |
        | Structured data analysis | ✅ Pandas tools over both CSVs |
        | ML predictions | ✅ Fraud probability + purchase amount |
        | Knowledge retrieval | ✅ Local RAG over markdown documents |
        | Citations from documents | ✅ Source filenames + chunk IDs |
        | Architecture documentation | ✅ `docs/ARCHITECTURE.md` |
        | Model rationale and metrics | ✅ `docs/MODEL_CARD.md` + `reports/metrics.json` |
        | Trade-offs and future improvements | ✅ README + architecture docs |
        | Live demo readiness | ✅ `docs/DEMO_SCRIPT.md` |
        """
    )

with tab4:
    st.dataframe(load_fraud_data(), use_container_width=True)

with tab5:
    st.dataframe(load_purchase_data(), use_container_width=True)

st.caption(
    "Prototype note: this system is intentionally local-first and free-tier friendly. "
    "Production upgrades are documented in README.md and docs/ARCHITECTURE.md."
)
