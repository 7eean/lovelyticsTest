from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .config import FRAUD_DATASET, PURCHASE_DATASET


FRAUD_RISK_COLUMNS = [
    "customer_risk_score",
    "merchant_risk_score",
    "ip_reputation_score",
    "transaction_velocity_24h",
    "failed_transactions_24h",
    "previous_fraud_reports",
    "distance_from_home_km",
    "distance_from_last_transaction_km",
    "is_international",
    "num_transactions_24h",
]


def load_fraud_data() -> pd.DataFrame:
    return pd.read_csv(FRAUD_DATASET)


def load_purchase_data() -> pd.DataFrame:
    return pd.read_csv(PURCHASE_DATASET)


def money(value: float) -> str:
    return f"${value:,.2f}"


def summarize_data() -> Dict[str, Any]:
    fraud_df = load_fraud_data()
    purchase_df = load_purchase_data()
    return {
        "fraud_rows": int(len(fraud_df)),
        "purchase_rows": int(len(purchase_df)),
        "fraud_rate": float(fraud_df["fraud"].mean()),
        "international_transactions": int(fraud_df["is_international"].sum()),
        "avg_fraud_amount": float(fraud_df.loc[fraud_df["fraud"] == 1, "transaction_amount"].mean()),
        "avg_legit_amount": float(fraud_df.loc[fraud_df["fraud"] == 0, "transaction_amount"].mean()),
        "avg_purchase_amount": float(purchase_df["purchase_amount"].mean()),
        "median_purchase_amount": float(purchase_df["purchase_amount"].median()),
        "unique_customers_fraud_dataset": int(fraud_df["customer_id"].nunique()),
        "unique_customers_purchase_dataset": int(purchase_df["customer_id"].nunique()),
    }


def compute_investigation_score(df: pd.DataFrame) -> pd.Series:
    """Rule-based triage score for explainable analyst prioritization.

    This is intentionally independent from the ML model. It provides a transparent
    baseline score that can be discussed with analysts and compared against model outputs.
    """
    available = [c for c in FRAUD_RISK_COLUMNS if c in df.columns]
    normalized = df[available].rank(pct=True)

    # Good IP reputation decreases risk, so invert it before averaging.
    if "ip_reputation_score" in normalized.columns:
        normalized["ip_reputation_score"] = 1 - normalized["ip_reputation_score"]

    penalties = []
    for col in ["shipping_address_match", "billing_address_match", "cvv_match", "card_present"]:
        if col in df.columns:
            penalties.append(1 - df[col].astype(float))
    if penalties:
        normalized["verification_mismatch_score"] = pd.concat(penalties, axis=1).mean(axis=1)

    return normalized.mean(axis=1)


def _risk_reasons(row: pd.Series) -> List[str]:
    reasons: List[str] = []
    if int(row.get("is_international", 0)) == 1:
        reasons.append("international transaction")
    if row.get("hour_of_day", 12) <= 5:
        reasons.append(f"unusual hour ({int(row.get('hour_of_day'))}:00)")
    if row.get("failed_transactions_24h", 0) > 3:
        reasons.append(f"{int(row.get('failed_transactions_24h'))} failed attempts in 24h")
    if row.get("customer_risk_score", 0) >= 0.7:
        reasons.append(f"high customer risk score ({row.get('customer_risk_score'):.2f})")
    if row.get("merchant_risk_score", 0) >= 0.7:
        reasons.append(f"high merchant risk score ({row.get('merchant_risk_score'):.2f})")
    if row.get("ip_reputation_score", 1) <= 0.35:
        reasons.append(f"weak IP reputation ({row.get('ip_reputation_score'):.2f})")
    if row.get("distance_from_home_km", 0) >= 100:
        reasons.append(f"large distance from home ({row.get('distance_from_home_km'):.1f} km)")
    if int(row.get("cvv_match", 1)) == 0:
        reasons.append("CVV mismatch")
    if int(row.get("card_present", 1)) == 0:
        reasons.append("card-not-present transaction")
    if int(row.get("shipping_address_match", 1)) == 0 or int(row.get("billing_address_match", 1)) == 0:
        reasons.append("address mismatch")
    if not reasons:
        reasons.append("elevated composite investigation score")
    return reasons


def get_high_risk_transactions(limit: int = 5) -> pd.DataFrame:
    df = load_fraud_data().copy()
    df["investigation_score"] = compute_investigation_score(df)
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
    ]
    available = [c for c in columns if c in df.columns]
    return df.sort_values("investigation_score", ascending=False).head(limit)[available]


def suspicious_transactions_markdown(limit: int = 5, scored_frame: pd.DataFrame | None = None) -> str:
    top = scored_frame.head(limit).copy() if scored_frame is not None else get_high_risk_transactions(limit)
    raw = load_fraud_data().set_index("transaction_id")
    lines = ["### Top transactions to investigate", ""]
    for _, row in top.iterrows():
        full_row = raw.loc[row["transaction_id"]]
        reasons = "; ".join(_risk_reasons(full_row))
        label = "known fraud" if int(full_row.get("fraud", 0)) == 1 else "labeled legitimate"
        model_part = ""
        if "model_fraud_probability" in row:
            model_part = f" Model fraud probability: **{float(row['model_fraud_probability']):.1%}**."
        lines.append(
            f"- **{row['transaction_id']} / {row['customer_id']}** — {money(float(row['transaction_amount']))}, "
            f"category `{row['merchant_category']}`, investigation score `{float(row['investigation_score']):.2f}`."
            f"{model_part} Reason: {reasons}. Dataset label: {label}."
        )
    return "\n".join(lines)


def build_customer_risk_profile(customer_id: str) -> str:
    fraud_df = load_fraud_data()
    customer_tx = fraud_df[fraud_df["customer_id"].str.lower() == customer_id.lower()].copy()
    if customer_tx.empty:
        return f"No transactions were found for customer `{customer_id}` in the fraud dataset."

    customer_tx["investigation_score"] = compute_investigation_score(customer_tx)
    fraud_rate = customer_tx["fraud"].mean()
    avg_score = customer_tx["investigation_score"].mean()
    avg_amount = customer_tx["transaction_amount"].mean()
    international_count = int(customer_tx["is_international"].sum())
    failed_sum = int(customer_tx["failed_transactions_24h"].sum())

    top_rows = customer_tx.sort_values("investigation_score", ascending=False)[
        ["transaction_id", "transaction_amount", "merchant_category", "hour_of_day", "is_international", "failed_transactions_24h", "fraud", "investigation_score"]
    ].head(10)

    recommendation = "High priority review" if avg_score >= 0.65 or fraud_rate > 0 else "Monitor under standard controls"
    return (
        f"### Customer risk profile: `{customer_id}`\n\n"
        f"- Transactions in dataset: **{len(customer_tx)}**\n"
        f"- Fraud label rate: **{fraud_rate:.1%}**\n"
        f"- Average investigation score: **{avg_score:.2f}**\n"
        f"- Average transaction amount: **{money(float(avg_amount))}**\n"
        f"- International transactions: **{international_count}**\n"
        f"- Total failed attempts across records: **{failed_sum}**\n"
        f"- Recommendation: **{recommendation}**\n\n"
        "#### Customer transactions\n\n"
        f"{top_rows.to_markdown(index=False)}"
    )


def answer_structured_question(question: str) -> str | None:
    q = question.lower()
    fraud_df = load_fraud_data()
    purchase_df = load_purchase_data()

    if "international" in q and ("how many" in q or "count" in q or "number" in q):
        count = int(fraud_df["is_international"].sum())
        rate = count / len(fraud_df)
        fraud_rate = fraud_df.loc[fraud_df["is_international"] == 1, "fraud"].mean()
        return (
            f"There are **{count} international transactions** out of {len(fraud_df)} total records "
            f"(**{rate:.1%}**). Fraud rate among international transactions: **{fraud_rate:.1%}**."
        )

    if "average" in q and "fraud" in q and ("legitimate" in q or "legit" in q or "fraudulent" in q):
        grouped = fraud_df.groupby("fraud")["transaction_amount"].agg(["count", "mean", "median"])
        legit = grouped.loc[0]
        fraud = grouped.loc[1]
        return (
            "### Average transaction amount by fraud label\n\n"
            f"- **Legitimate**: {money(float(legit['mean']))} average, {money(float(legit['median']))} median, n={int(legit['count'])}\n"
            f"- **Fraudulent**: {money(float(fraud['mean']))} average, {money(float(fraud['median']))} median, n={int(fraud['count'])}"
        )

    if "failed attempts" in q or "failed transactions" in q:
        count = int((fraud_df["failed_transactions_24h"] > 3).sum())
        examples = fraud_df.loc[
            fraud_df["failed_transactions_24h"] > 3,
            ["transaction_id", "customer_id", "failed_transactions_24h", "transaction_amount", "fraud"],
        ].head(5)
        return f"**{count} transactions** had more than 3 failed attempts in 24 hours.\n\nExamples:\n\n{examples.to_markdown(index=False)}"

    if "gold" in q and "silver" in q:
        comparison = purchase_df.groupby("membership_tier")["purchase_amount"].agg(["count", "mean", "median", "min", "max"])
        subset = comparison.loc[[idx for idx in comparison.index if str(idx).lower() in {"gold", "silver"}]]
        return "### Gold vs Silver purchase pattern comparison\n\n" + subset.to_markdown(floatfmt=",.2f")

    if "highest risk" in q or "high-risk" in q or "investigate first" in q or "top 5" in q or "suspicious" in q:
        return suspicious_transactions_markdown(limit=5)

    if "patterns" in q and "international" in q and "domestic" in q:
        grouped = fraud_df.groupby("is_international").agg(
            transactions=("transaction_id", "count"),
            fraud_rate=("fraud", "mean"),
            avg_amount=("transaction_amount", "mean"),
            avg_failed_attempts=("failed_transactions_24h", "mean"),
            avg_customer_risk=("customer_risk_score", "mean"),
            avg_merchant_risk=("merchant_risk_score", "mean"),
        )
        grouped.index = ["Domestic", "International"] if len(grouped) == 2 else grouped.index
        return "### International vs domestic fraud patterns\n\n" + grouped.to_markdown(floatfmt=",.3f")

    if "customer" in q and "cust" in q and ("history" in q or "risk" in q or "assess" in q):
        import re

        match = re.search(r"(cust[0-9]+)", question, flags=re.IGNORECASE)
        if match:
            return build_customer_risk_profile(match.group(1).upper())

    return None
