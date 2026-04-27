# Model Card

## Overview

This project trains two tabular ML models:

1. Fraud detection classifier.
2. Purchase amount regression model.

The goal is not to maximize benchmark performance on a tiny dataset, but to demonstrate sound AI engineering methodology: preprocessing, holdout metrics, model persistence, inference contracts, and explainable usage inside an agent workflow.

---

## Fraud detection model

### Task

Binary classification.

- Dataset: `data/fraud_dataset.csv`
- Target: `fraud`
- Positive class: `1`, fraudulent transaction
- Negative class: `0`, legitimate transaction

### Algorithm

`RandomForestClassifier`

### Rationale

Random Forest is a strong baseline for mixed tabular data because it:

- captures non-linear relationships,
- handles feature interactions,
- works well on small datasets,
- supports probability outputs,
- is easy to explain as a baseline,
- does not require heavy tuning.

### Preprocessing

- ID columns removed:
  - `transaction_id`
  - `customer_id`
- Numeric columns:
  - median imputation,
  - standard scaling.
- Categorical columns:
  - most frequent imputation,
  - one-hot encoding.

### Metrics

Metrics are generated into:

```text
reports/metrics.json
```

Expected metrics include:

- accuracy,
- precision,
- recall,
- F1,
- ROC-AUC,
- test row count,
- positive rate.

### Limitations

- Only 100 records.
- Metrics are sensitive to the train/test split.
- Real fraud systems need calibration, threshold tuning, drift monitoring, and analyst feedback loops.
- Probability should support triage, not fully automate decisions.

---

## Purchase prediction model

### Task

Regression.

- Dataset: `data/product_purchase_dataset.csv`
- Target: `purchase_amount`

### Algorithm

`GradientBoostingRegressor`

### Rationale

Gradient Boosting is a strong lightweight tabular regression baseline because it:

- captures non-linear relationships,
- handles mixed feature effects after preprocessing,
- is more expressive than linear regression,
- remains easy to run locally.

### Metrics

Metrics are generated into:

```text
reports/metrics.json
```

Expected metrics include:

- MAE,
- RMSE,
- R²,
- test row count,
- target mean.

### Limitations

- Only 100 customer rows.
- No time-based validation.
- No hyperparameter optimization.
- No production feedback loop.

---

## Responsible AI and risk controls

For production, this system should include:

- human-in-the-loop review,
- model monitoring,
- data drift monitoring,
- bias/fairness checks,
- explainability such as SHAP,
- threshold governance,
- audit logs,
- PII masking,
- access controls,
- clear disclaimers that model output is decision support.
