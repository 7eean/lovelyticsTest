# Demo Script

Use this script during the technical interview.

---

## 1. Open the app

```bash
streamlit run app.py
```

Explain:

> I built a local-first Financial AI Agent for fraud analysts. It combines structured analytics, ML predictions, and financial knowledge retrieval in a single conversational workflow.

---

## 2. Show the high-level metrics

Point to:

- fraud records,
- purchase records,
- fraud rate,
- international transactions,
- average purchase.

Explain:

> The interface starts with dataset-level context so the analyst understands the sample before asking questions.

---

## 3. Run suspicious transaction workflow

Question:

```text
Which transactions look suspicious and why? Show me the top 5 with explanations
```

Explain:

> This is the core hybrid workflow. The agent ranks transactions using a transparent investigation score, enriches the queue with the fraud model probability, and grounds the explanation in the financial knowledge base.

Show:

- routing trace,
- tools used,
- top 5 transactions,
- model probability,
- risk reasons,
- knowledge citations.

---

## 4. Run fraud prediction

Question:

```text
Predict if this transaction is fraudulent: $1,250 purchase at electronics store, international, 3am, from a 2-month-old account
```

Explain:

> The agent parses the natural-language scenario into model features, applies the fraud classifier, returns a probability, and explains the interpreted inputs.

---

## 5. Run purchase prediction

Question:

```text
What's the expected purchase amount for a 45-year-old customer with Platinum membership who made 20 transactions last month in the Home category?
```

Explain:

> This demonstrates the second required ML model: a regression model predicting customer purchase amount.

---

## 6. Run knowledge retrieval

Question:

```text
What are the key components of PCI DSS compliance?
```

Explain:

> The agent retrieves grounded information from the provided financial markdown documents and cites source filenames and chunk IDs.

---

## 7. Show documentation

Open:

- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/MODEL_CARD.md`
- `reports/metrics.json`
- `reports/data_insights.md`

Explain:

> I prioritized architecture, trade-offs, and a realistic production path, as requested in the assessment. The local prototype can evolve into Databricks + MLflow + Vector Search + governed tool-calling.

---

## 8. Close with production roadmap

Suggested wording:

> In production, I would move datasets into Delta Lake, track models with MLflow, serve models through governed endpoints, move retrieval to Databricks Vector Search, add audit logs and RBAC, and capture analyst feedback for monitoring and retraining.
