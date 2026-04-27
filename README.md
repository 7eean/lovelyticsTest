# Financial AI Agent — Lovelytics GenAI Technical Assessment

Senior AI Engineer delivery for the **Lovelytics GenAI / AI Engineer** technical assessment.

This repository contains a local-first AI assistant for financial fraud analysts. The system combines:

1. **Structured data analysis** over transaction and customer purchase datasets.
2. **Machine Learning inference** with two trained tabular models.
3. **Knowledge retrieval / RAG** over financial services documentation.
4. **Conversational agent orchestration** that routes natural-language questions to the right analytical tools.

The implementation is intentionally practical: it runs locally, requires no paid API keys, avoids unnecessary cloud cost, and documents how the same architecture can evolve into a production-grade cloud-native platform.

---

## Executive summary

The assessment asks for a prototype AI assistant that can understand natural language, query transaction databases, apply fraud detection models, retrieve financial knowledge, and provide intelligent responses.

This solution implements that end-to-end flow:

```text
User question
   ↓
Streamlit interface
   ↓
Agent router
   ├── Structured analytics tool: Pandas over CSVs
   ├── Fraud model tool: binary classification
   ├── Purchase model tool: regression
   ├── Knowledge retriever: local RAG over markdown docs
   └── Hybrid workflows: data + ML + knowledge in one answer
   ↓
Auditable analyst response with routing trace, metrics, and citations
```

---

## Requirement coverage

| PDF requirement | Implementation |
|---|---|
| Fraud detection model | `RandomForestClassifier` trained on `fraud_dataset.csv`, target `fraud` |
| Purchase prediction model | `GradientBoostingRegressor` trained on `product_purchase_dataset.csv`, target `purchase_amount` |
| Conversational interface | Streamlit analyst workspace in `app.py` |
| Natural language understanding | Deterministic agent router in `src/agent.py` |
| Structured data queries | Pandas analytics in `src/data_utils.py` |
| ML predictions | Fraud probability + purchase amount prediction in `src/modeling.py` |
| Financial knowledge retrieval | Local RAG over 20 markdown docs in `src/rag.py` |
| Citations | RAG answers include source filename and chunk ID |
| Architecture documentation | `docs/ARCHITECTURE.md` |
| Model rationale and performance metrics | `docs/MODEL_CARD.md` and `reports/metrics.json` |
| Key data insights | `reports/data_insights.md` |
| Trade-offs and decisions | README + `docs/ARCHITECTURE.md` |
| Live demo readiness | `docs/DEMO_SCRIPT.md` |

---

## Quick start

```bash
cd lovelytics_financial_ai_agent_SENIOR_FINAL

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

python train_models.py

streamlit run app.py
```

Open the local Streamlit URL, usually:

```text
http://localhost:8501
```

### Windows helper

```bash
run_windows.bat
```

### macOS/Linux helper

```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

---

## Project structure

```text
.
├── app.py                         # Streamlit analyst workspace
├── train_models.py                # Trains models, builds RAG index, writes reports
├── requirements.txt
├── README.md
├── pyproject.toml
├── data/
│   ├── fraud_dataset.csv
│   ├── product_purchase_dataset.csv
│   └── financial_documents/       # 20 markdown knowledge documents
├── src/
│   ├── agent.py                   # Router and orchestration layer
│   ├── config.py                  # Paths/constants
│   ├── data_utils.py              # Data analysis, risk scoring, insights
│   ├── modeling.py                # ML training/inference utilities
│   ├── rag.py                     # Local RAG over markdown docs
│   └── reporting.py               # Generated insights and metrics
├── docs/
│   ├── ARCHITECTURE.md
│   ├── MODEL_CARD.md
│   └── DEMO_SCRIPT.md
├── models/                        # Generated local artifacts
└── reports/                       # Generated metrics and insights
```

---

## What the app demonstrates

### 1. Structured analytics

Example questions:

```text
How many international transactions are in the dataset?
```

```text
What's the average transaction amount for fraudulent vs legitimate transactions?
```

```text
How many transactions had more than 3 failed attempts in 24 hours?
```

```text
Compare purchase patterns between Gold and Silver membership tiers
```

### 2. Predictive ML

Example questions:

```text
Predict if this transaction is fraudulent: $1,250 purchase at electronics store, international, 3am, from a 2-month-old account
```

```text
What's the expected purchase amount for a 45-year-old customer with Platinum membership who made 20 transactions last month in the Home category?
```

### 3. Knowledge retrieval

Example questions:

```text
What are the common indicators of credit card fraud?
```

```text
Explain the KYC procedures for high-risk customers
```

```text
What are the key components of PCI DSS compliance?
```

```text
Summarize the machine learning approaches for fraud detection
```

### 4. Hybrid analyst workflow

Example questions:

```text
Which transactions look suspicious and why? Show me the top 5 with explanations
```

```text
What fraud patterns exist in international transactions vs domestic ones?
```

```text
Analyze customer CUST7823's transaction history and assess their fraud risk
```

The hybrid workflow is the core value: the agent does not merely answer with a static paragraph. It combines dataset analytics, model probabilities, transparent risk indicators, and cited financial-domain context.

---

## ML design

### Fraud model

- Algorithm: `RandomForestClassifier`
- Target: `fraud`
- Output: fraud label + probability
- Why:
  - Strong baseline for small tabular datasets.
  - Handles non-linear feature interactions.
  - Produces probability estimates for triage.
  - Works well with mixed numeric/categorical features.
  - `class_weight="balanced"` helps with class imbalance.

### Purchase prediction model

- Algorithm: `GradientBoostingRegressor`
- Target: `purchase_amount`
- Output: predicted purchase amount
- Why:
  - Good tabular regression baseline.
  - Captures non-linear relationships.
  - Lightweight and easy to run locally.

### Preprocessing

Both models use scikit-learn pipelines:

- Numeric median imputation.
- Numeric scaling.
- Categorical most-frequent imputation.
- One-hot encoding.
- ID-like columns excluded to avoid memorization/leakage.

---

## RAG design

The financial documents are markdown files. The prototype:

1. Loads and chunks markdown documents.
2. Builds a local TF-IDF index.
3. Retrieves top-k relevant chunks for a question.
4. Returns grounded snippets with source filenames and chunk IDs.

This is intentionally local and deterministic. In production, the retriever could be replaced by Databricks Vector Search, FAISS, Chroma, Azure AI Search, or cloud embeddings without changing the agent contract.

---

## Key engineering decisions

### Local-first over cloud deployment

The assessment explicitly allows local development and mocks for expensive compute. The solution prioritizes a complete, auditable prototype over unnecessary cloud setup.

### Deterministic router over heavy agent framework

A manual router is easier to test, debug, and explain in an interview. For production, this can evolve into an LLM tool-calling router with strict tool schemas, policies, and audit logs.

### TF-IDF over paid embeddings

TF-IDF is less semantically powerful than dense embeddings, but it is free, deterministic, fast, and sufficient to prove the RAG architecture.

### Analyst-in-the-loop over full automation

Fraud decisions should not be fully automated. The app ranks suspicious transactions and explains risk indicators, but the final decision remains with a human analyst.

---

## Production evolution

A production cloud-native version could use:

```text
Data layer:
  Databricks Delta Lake
  Feature engineering jobs
  Data quality checks

ML layer:
  MLflow experiment tracking
  MLflow model registry
  Batch / online inference
  Drift and calibration monitoring

Knowledge layer:
  Databricks Vector Search or managed vector DB
  Document ingestion pipeline
  Retrieval evaluation

Agent layer:
  Tool-calling LLM
  Governed tools for SQL, ML inference, RAG
  Guardrails and policy checks

Application layer:
  FastAPI backend
  React or Streamlit analyst UI
  Authentication, authorization, and audit logs
```

Recommended next steps:

- Add MLflow tracking and model registry.
- Add SHAP explanations for transaction-level interpretability.
- Add analyst feedback loop.
- Add model calibration and threshold tuning.
- Add role-based access control.
- Add PII masking and audit logs.
- Add automated tests and CI.
- Add retrieval evaluation and hallucination checks.
- Add monitoring for false positives, false negatives, drift, and data quality.

---

## How to run the live demo

1. Start the app with `streamlit run app.py`.
2. Open the sidebar example questions.
3. Run:
   - suspicious transactions question,
   - fraud prediction question,
   - purchase prediction question,
   - KYC / PCI / fraud indicators knowledge question.
4. Show:
   - routing trace,
   - tools used,
   - model metrics,
   - investigation queue,
   - assessment checklist tab,
   - docs and production roadmap.

A detailed walkthrough is included in `docs/DEMO_SCRIPT.md`.

---

## Repository hygiene

The repo is ready to push:

- `.venv/`, `venv/`, cache folders, logs, and local secrets are ignored.
- Generated models and reports are intentionally included because they are small and useful for review.
- No API keys are required.
- No paid services are required.
#   l o v e l y t i c s T e s t  
 