from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import FRAUD_MODEL_PATH, METRICS_PATH, MODELS_DIR, PURCHASE_MODEL_PATH, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from .data_utils import load_fraud_data, load_purchase_data


ID_COLUMNS = {"transaction_id", "customer_id"}


def _safe_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _feature_columns(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    X = df.drop(columns=[target])
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    numeric = [c for c in numeric if c not in ID_COLUMNS and not c.endswith("_id")]
    categorical = [c for c in categorical if c not in ID_COLUMNS and not c.endswith("_id")]
    return numeric, categorical


def _build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    numeric_features, categorical_features = _feature_columns(df, target)
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _safe_one_hot_encoder())]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features), ("cat", categorical_transformer, categorical_features)],
        remainder="drop",
    )


def train_fraud_model(random_state: int = RANDOM_STATE) -> Tuple[Pipeline, Dict[str, float]]:
    df = load_fraud_data()
    target = "fraud"
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state, stratify=stratify
    )
    model = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(df, target)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else 0.0,
        "test_rows": float(len(y_test)),
        "positive_rate_test": float(y_test.mean()),
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics, "columns": X.columns.tolist()}, FRAUD_MODEL_PATH)
    return model, metrics


def train_purchase_model(random_state: int = RANDOM_STATE) -> Tuple[Pipeline, Dict[str, float]]:
    df = load_purchase_data()
    target = "purchase_amount"
    X = df.drop(columns=[target])
    y = df[target].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=random_state)
    model = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(df, target)),
            (
                "regressor",
                GradientBoostingRegressor(
                    random_state=random_state,
                    n_estimators=180,
                    learning_rate=0.045,
                    max_depth=3,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
        "r2": float(r2_score(y_test, pred)),
        "test_rows": float(len(y_test)),
        "target_mean_test": float(y_test.mean()),
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "metrics": metrics, "columns": X.columns.tolist()}, PURCHASE_MODEL_PATH)
    return model, metrics


def load_or_train_models() -> Dict[str, Any]:
    if not FRAUD_MODEL_PATH.exists() or not PURCHASE_MODEL_PATH.exists():
        train_all()
    return {"fraud": joblib.load(FRAUD_MODEL_PATH), "purchase": joblib.load(PURCHASE_MODEL_PATH)}


def _base_sample(df: pd.DataFrame, target: str) -> Dict[str, Any]:
    features = df.drop(columns=[target])
    sample: Dict[str, Any] = features.median(numeric_only=True).to_dict()
    for col in features.columns:
        if col not in sample:
            sample[col] = features[col].mode(dropna=True).iloc[0]
    return sample


def _extract_amount(text: str) -> float | None:
    match = re.search(r"\$?\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)", text)
    return float(match.group(1).replace(",", "")) if match else None


def create_fraud_sample_from_text(text: str) -> pd.DataFrame:
    df = load_fraud_data()
    sample = _base_sample(df, "fraud")
    t = text.lower()
    amount = _extract_amount(text)
    if amount is not None:
        sample["transaction_amount"] = amount
    if "international" in t:
        sample["is_international"] = 1
        sample["country"] = "International"
        sample["distance_from_home_km"] = max(float(sample.get("distance_from_home_km", 0)), 250.0)
        # Derived defaults for a synthetic natural-language scenario. In a real system
        # these fields would come from transaction telemetry, device intelligence,
        # and customer profile services.
        if "ip_reputation_score" in sample:
            sample["ip_reputation_score"] = min(float(sample.get("ip_reputation_score", 1)), 0.35)
    if "domestic" in t:
        sample["is_international"] = 0
        sample["country"] = "USA"
    if "3am" in t or "3 am" in t or "03:00" in t:
        sample["hour_of_day"] = 3
        if "transaction_velocity_24h" in sample:
            sample["transaction_velocity_24h"] = max(float(sample.get("transaction_velocity_24h", 0)), 4)
    age_match = re.search(r"([0-9]+)[-\s]?year[-\s]?old|age\s*([0-9]+)", t)
    if age_match and "customer_age" in sample:
        sample["customer_age"] = int(age_match.group(1) or age_match.group(2))
    month_match = re.search(r"([0-9]+)[-\s]?month[-\s]?old", t)
    if month_match and "account_age_days" in sample:
        sample["account_age_days"] = int(month_match.group(1)) * 30
        if int(month_match.group(1)) <= 3 and "customer_risk_score" in sample:
            sample["customer_risk_score"] = max(float(sample.get("customer_risk_score", 0)), 0.72)
    for category in ["electronics", "grocery", "fashion", "travel", "restaurant", "home"]:
        if category in t and "merchant_category" in sample:
            sample["merchant_category"] = category
            if category in {"electronics", "travel"} and "merchant_risk_score" in sample:
                sample["merchant_risk_score"] = max(float(sample.get("merchant_risk_score", 0)), 0.65)
    failed_match = re.search(r"([0-9]+)\s+failed", t)
    if failed_match:
        sample["failed_transactions_24h"] = int(failed_match.group(1))
    elif "failed" in t:
        sample["failed_transactions_24h"] = max(int(sample.get("failed_transactions_24h", 0)), 3)
    if "cvv mismatch" in t:
        sample["cvv_match"] = 0
    if "card not present" in t or "online" in t:
        sample["card_present"] = 0
    return pd.DataFrame([sample])


def create_purchase_sample_from_text(text: str) -> pd.DataFrame:
    df = load_purchase_data()
    sample = _base_sample(df, "purchase_amount")
    t = text.lower()
    age_match = re.search(r"([0-9]+)[-\s]?year[-\s]?old|age\s*([0-9]+)", t)
    if age_match:
        sample["age"] = int(age_match.group(1) or age_match.group(2))
    tx_match = re.search(r"([0-9]+)\s+transactions", t)
    if tx_match:
        sample["num_transactions_last_month"] = int(tx_match.group(1))
    for tier in ["bronze", "silver", "gold", "platinum"]:
        if tier in t:
            sample["membership_tier"] = tier
    for category in ["home", "electronics", "fashion", "sports", "beauty", "grocery"]:
        if category in t:
            sample["preferred_category"] = category
    return pd.DataFrame([sample])


def predict_fraud_from_text(text: str) -> Dict[str, Any]:
    artifacts = load_or_train_models()
    sample = create_fraud_sample_from_text(text)
    model = artifacts["fraud"]["model"]
    pred = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0][1])
    return {"prediction": pred, "fraud_probability": probability, "sample": sample, "metrics": artifacts["fraud"]["metrics"], "model_name": "RandomForestClassifier"}


def predict_purchase_from_text(text: str) -> Dict[str, Any]:
    artifacts = load_or_train_models()
    sample = create_purchase_sample_from_text(text)
    model = artifacts["purchase"]["model"]
    prediction = float(model.predict(sample)[0])
    return {"predicted_purchase_amount": prediction, "sample": sample, "metrics": artifacts["purchase"]["metrics"], "model_name": "GradientBoostingRegressor"}


def train_all() -> Dict[str, Dict[str, float]]:
    _, fraud_metrics = train_fraud_model()
    _, purchase_metrics = train_purchase_model()
    metrics = {"fraud_model": fraud_metrics, "purchase_model": purchase_metrics}
    REPORTS_DIR.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def score_existing_transactions(limit: int = 5) -> pd.DataFrame:
    """Rank existing transactions with both transparent rules and model probability."""
    from .data_utils import compute_investigation_score

    artifacts = load_or_train_models()
    df = load_fraud_data().copy()
    model = artifacts["fraud"]["model"]
    X = df.drop(columns=["fraud"])
    df["model_fraud_probability"] = model.predict_proba(X)[:, 1]
    df["investigation_score"] = compute_investigation_score(df)

    # Blend a transparent rules score with model output. This is an analyst-facing
    # prioritization score, not a training target.
    df["combined_priority_score"] = (0.55 * df["model_fraud_probability"]) + (0.45 * df["investigation_score"])

    columns = [
        "transaction_id",
        "customer_id",
        "transaction_amount",
        "merchant_category",
        "country",
        "hour_of_day",
        "is_international",
        "failed_transactions_24h",
        "customer_risk_score",
        "merchant_risk_score",
        "ip_reputation_score",
        "fraud",
        "investigation_score",
        "model_fraud_probability",
        "combined_priority_score",
    ]
    return df.sort_values("combined_priority_score", ascending=False).head(limit)[columns]
