from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "financial_documents"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

FRAUD_DATASET = DATA_DIR / "fraud_dataset.csv"
PURCHASE_DATASET = DATA_DIR / "product_purchase_dataset.csv"

FRAUD_MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
PURCHASE_MODEL_PATH = MODELS_DIR / "purchase_model.joblib"
RAG_INDEX_PATH = MODELS_DIR / "rag_index.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
INSIGHTS_PATH = REPORTS_DIR / "data_insights.md"

RANDOM_STATE = 42
TEST_SIZE = 0.25
