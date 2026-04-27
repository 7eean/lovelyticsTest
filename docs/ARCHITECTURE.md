# Architecture

## Goal

Build a prototype AI assistant for financial fraud analysts that can answer natural-language questions by combining:

- structured data analytics,
- machine learning predictions,
- financial-domain knowledge retrieval,
- conversational explanations.

The design favors clarity, auditability, and extensibility over unnecessary infrastructure complexity.

---

## Logical architecture

```text
Fraud analyst
    │
    ▼
Streamlit UI
    │
    ▼
Agent router
    │
    ├── Data analytics tool
    │   └── Pandas queries over CSV datasets
    │
    ├── Fraud model tool
    │   └── RandomForestClassifier fraud probability
    │
    ├── Purchase model tool
    │   └── GradientBoostingRegressor purchase prediction
    │
    ├── Knowledge retriever
    │   └── TF-IDF index over financial markdown documents
    │
    └── Hybrid workflow
        └── Combines analytics + ML + retrieved evidence
```

---

## Runtime flow

1. User asks a question in Streamlit.
2. `src.agent.route_intent()` classifies the request into:
   - `data_analysis`
   - `prediction`
   - `knowledge_retrieval`
   - `hybrid_prediction`
   - `hybrid_investigation`
   - `hybrid_analysis`
3. The agent calls one or more tools:
   - Pandas analytics,
   - fraud classifier,
   - purchase regressor,
   - RAG retriever.
4. The response includes:
   - routing trace,
   - tools used,
   - result,
   - explanation,
   - metrics when relevant,
   - source citations for knowledge retrieval.

---

## Why this architecture

### Separation of concerns

Each layer is independent:

- `data_utils.py` handles data analytics.
- `modeling.py` handles training and inference.
- `rag.py` handles knowledge retrieval.
- `agent.py` handles routing and orchestration.
- `app.py` handles presentation.

This makes the system easy to test, extend, and replace.

### Auditability

Fraud workflows require explainability. The prototype exposes:

- intent,
- routing reason,
- tools used,
- model metrics,
- risk factors,
- document sources.

### Cost awareness

The prototype uses only local open-source libraries. No API keys, cloud accounts, or paid services are required.

---

## Trade-offs

### Manual router vs LLM router

A manual router is less flexible than an LLM router, but it is deterministic and easier to explain in a technical interview. A production system could replace it with function calling and strict tool schemas.

### TF-IDF vs embeddings

TF-IDF is less powerful semantically than embeddings, but it is deterministic, free, and sufficient to show the retrieval pattern.

### Small dataset limitation

The datasets contain 100 rows each, so model metrics should be interpreted as prototype signals, not production performance estimates. The project uses a holdout split to demonstrate methodology.

### Streamlit vs API + frontend

Streamlit accelerates the prototype and demo. A production version should expose tools via FastAPI and use a more governed frontend.

---

## Production-grade evolution

### Databricks architecture

```text
Raw data
  ↓
Delta Lake bronze/silver/gold tables
  ↓
Feature engineering jobs
  ↓
Feature Store
  ↓
MLflow experiments + model registry
  ↓
Batch scoring / Model Serving
  ↓
Agent tools
```

### Knowledge architecture

```text
Markdown / policies / compliance docs
  ↓
Document ingestion
  ↓
Chunking + metadata enrichment
  ↓
Embedding generation
  ↓
Databricks Vector Search
  ↓
Retriever tool with source citations
```

### Agent architecture

```text
LLM tool-calling router
  ├── SQL analytics tool
  ├── Fraud model endpoint
  ├── Purchase model endpoint
  ├── RAG retriever
  └── Guardrail / policy validation tool
```

### Governance

Production should include:

- RBAC,
- audit logs,
- PII masking,
- tool-call logging,
- prompt/version management,
- model monitoring,
- drift monitoring,
- threshold management,
- human-in-the-loop review,
- feedback capture.
